package translation

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/claude_messages"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/convdiag"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/media"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/gemini"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/QuantumNous/new-api/relaykit/types"
)

type request struct {
	source            any
	model             string
	stream            *bool
	temperature, topP *float64
	topK              *int
	limit             *uint
	stops             []string
	system            string
	turns             []turn
	intent            reasoning.Intent
	schema            json.RawMessage
}

func (r *request) append(t turn) {
	if len(t.parts) == 0 && t.token == "" {
		return
	}
	r.turns = append(r.turns, t)
}

func (r *request) readResponses(input json.RawMessage) error {
	if s := str(input); kitutil.GetJsonType(input) == "string" {
		r.append(turn{role: "user", parts: []part{{kind: "text", text: s}}})
		return nil
	}
	var items []map[string]json.RawMessage
	if err := kitutil.Unmarshal(input, &items); err != nil {
		return err
	}
	for _, item := range items {
		role := str(item["role"])
		kind := str(item["type"])
		if role == "" {
			role = "assistant"
		}
		t := turn{role: role}
		switch kind {
		case "message", "":
			if text := str(item["content"]); text != "" {
				t.add(part{kind: "text", text: text})
			} else {
				var content any
				if err := kitutil.Unmarshal(item["content"], &content); err != nil {
					return err
				}
				if role == "assistant" || role == "system" || role == "developer" {
					var blocks []dto.ResponsesOutputContent
					if err := kitutil.Unmarshal(item["content"], &blocks); err != nil {
						return err
					}
					for _, b := range blocks {
						t.add(part{kind: "text", text: b.Text})
					}
				} else {
					t.add(part{kind: "rich", args: content})
				}
			}
		case "function_call_output", "custom_tool_call_output":
			t.role = "user"
			var out any
			_ = kitutil.Unmarshal(item["output"], &out)
			t.add(part{kind: "result", id: str(item["call_id"]), args: out})
		default:
			if kind == "custom_tool_call" && str(item["name"]) == "" {
				return fmt.Errorf("custom_tool_call item is missing name")
			}
			var b dto.ResponsesOutput
			if err := kitutil.Unmarshal(raw(item), &b); err != nil {
				return err
			}
			t.response(b)
		}
		n := len(r.turns)
		if t.role == "assistant" && n > 0 && r.turns[n-1].role == "assistant" {
			last := &r.turns[n-1]
			last.parts = append(last.parts, t.parts...)
			if t.token != "" {
				last.token = t.token
			}
		} else {
			r.append(t)
		}
	}
	return nil
}
func read(ctx context.Context, info convmeta.Meta, in any) (request, error) {
	r := request{source: in, model: convmeta.UpstreamModelName(info)}
	var ds []types.ConversionDiagnostic
	var err error
	switch v := in.(type) {
	case *dto.GeneralOpenAIRequest:
		r.model, r.limit, r.temperature, r.topP, r.topK, r.stream = v.Model, v.MaxCompletionTokens, v.Temperature, v.TopP, v.TopK, v.Stream
		if r.limit == nil {
			r.limit = v.MaxTokens
		}
		r.stops = gemini.ParseStopSequences(v.Stop)
		for _, m := range v.Messages {
			t := turn{role: m.Role}
			if m.Role == "tool" {
				t.role = "user"
				t.add(part{kind: "result", id: m.ToolCallId, args: m.Content})
			} else {
				t.chat(m)
				if !m.IsStringContent() && m.Content != nil {
					calls := t.parts
					t.parts = nil
					for _, b := range m.ParseContent() {
						if b.Type == "text" {
							t.add(part{kind: "text", text: b.Text})
						} else {
							t.add(part{kind: "attachment", args: b})
						}
					}
					for _, p := range calls {
						if p.kind != "text" {
							t.add(p)
						}
					}
				}
			}
			r.append(t)
		}
		r.intent, ds, err = reasoning.FromOpenAIChat(v)
	case *dto.OpenAIResponsesRequest:
		r.model, r.limit, r.temperature, r.topP, r.stream = v.Model, v.MaxOutputTokens, v.Temperature, v.TopP, v.Stream
		if err := oairesponses.ValidateRequestChatUnsupportedFields(v); err != nil {
			return r, err
		}
		r.system = str(v.Instructions)
		if len(v.Input) > 0 {
			if e := r.readResponses(v.Input); e != nil {
				return r, e
			}
		}
		r.intent, ds, err = reasoning.FromOpenAIResponses(v)
	case *dto.ClaudeRequest:
		r.model, r.limit, r.temperature, r.topP, r.topK, r.stream = v.Model, v.MaxTokens, v.Temperature, v.TopP, v.TopK, v.Stream
		r.stops = v.StopSequences
		if s, ok := v.System.(string); ok {
			r.system = s
		} else {
			var t turn
			t.claude(v.ParseSystem())
			r.system = t.text("text")
		}
		for _, m := range v.Messages {
			t := turn{role: m.Role}
			if m.IsStringContent() {
				t.add(part{kind: "text", text: m.GetStringContent()})
			} else {
				blocks, e := m.ParseContent()
				if e != nil {
					return r, e
				}
				t.claude(blocks)
			}
			r.append(t)
		}
		r.intent, _, err = claudemessages.Intent(ctx, v, info)
		if r.limit == nil {
			r.limit = v.MaxTokensToSample
		}
		var format struct{ Schema json.RawMessage }
		_ = kitutil.Unmarshal(v.OutputFormat, &format)
		if len(v.OutputConfig) > 0 {
			var cfg struct {
				Format struct{ Schema json.RawMessage }
			}
			_ = kitutil.Unmarshal(v.OutputConfig, &cfg)
			if len(cfg.Format.Schema) > 0 {
				format = cfg.Format
			}
		}
		r.schema = format.Schema
	case *dto.GeminiChatRequest:
		g := v.GenerationConfig
		r.limit, r.temperature, r.topP, r.stops = g.MaxOutputTokens, g.Temperature, g.TopP, g.StopSequences
		if g.TopK != nil {
			k := int(*g.TopK)
			r.topK = &k
		}
		stream := info != nil && info.GetIsStream()
		r.stream = &stream
		if v.SystemInstructions != nil {
			var t turn
			t.gemini(v.SystemInstructions.Parts)
			r.system = t.text("text")
		}
		for _, m := range v.Contents {
			t := turn{role: "user"}
			if m.Role == "model" {
				t.role = "assistant"
			}
			t.gemini(m.Parts)
			r.append(t)
		}
		r.schema = g.ResponseJsonSchema
		if len(r.schema) == 0 && g.ResponseSchema != nil {
			s, _ := gemini.OpenAPISchemaToJSONSchema(g.ResponseSchema)
			r.schema = raw(s)
		}
		normalized := *v
		if info != nil && g.ThinkingConfig != nil {
			cfg := *g.ThinkingConfig
			normalized.GenerationConfig.ThinkingConfig = &cfg
			_, diagnostics, e := reasoning.NormalizeGeminiThinkingConfig(info.GetOriginModelName(), &normalized.GenerationConfig)
			if e != nil {
				return r, reasoning.AsClientError(e)
			}
			convdiag.Add(ctx, diagnostics...)
		}
		r.intent, ds, err = reasoning.FromGemini(&normalized)
		if info != nil {
			r.intent = reasoning.ResolveGeminiDefault(info.GetOriginModelName(), r.intent)
		}
	default:
		return r, fmt.Errorf("unsupported request %T", in)
	}
	convdiag.Add(ctx, ds...)
	if err != nil {
		return r, reasoning.AsClientError(err)
	}
	return r, nil
}

// Match explicit call IDs before falling back to FIFO by function name.
// In particular, a result must not consume an unrelated parallel call.
func (r *request) pair(ctx context.Context) {
	var pending []part
	names := map[string]string{}
	for _, t := range r.turns {
		for _, p := range t.parts {
			if p.kind == "call" && p.id != "" && names[p.id] == "" {
				names[p.id] = p.name
			}
		}
	}
	for i, t := range r.turns {
		parts := t.parts[:0]
		for _, p := range t.parts {
			switch p.kind {
			case "call":
				if p.id == "" {
					p.id = "call_" + kitutil.GetUUID()
				}
				pending = append(pending, p)
			case "result":
				if p.id != "" {
					for j, c := range pending {
						if c.id == p.id {
							pending = append(pending[:j], pending[j+1:]...)
							break
						}
					}
					if p.name == "" {
						p.name = names[p.id]
					}
					if p.name == "" {
						convdiag.Add(ctx, types.ConversionDiagnostic{Code: "orphan_tool_result", Message: "Tool result has no matching call", Severity: types.ConversionDiagnosticWarning})
					}
					parts = append(parts, p)
					continue
				}
				found := -1
				for j, c := range pending {
					if p.name == c.name {
						found = j
						break
					}
				}
				if found < 0 {
					convdiag.Add(ctx, types.ConversionDiagnostic{Code: "orphan_tool_result", Message: "Tool result has no matching call", Severity: types.ConversionDiagnosticWarning})
					continue
				}
				p.id, p.name = pending[found].id, pending[found].name
				pending = append(pending[:found], pending[found+1:]...)
			}
			parts = append(parts, p)
		}
		r.turns[i].parts = parts
	}
}
func (t turn) asGemini(ctx context.Context, info convmeta.Meta, restored bool) (dto.GeminiChatContent, error) {
	c := dto.GeminiChatContent{Role: "user"}
	if t.role == "assistant" {
		c.Role = "model"
	}
	for _, p := range t.parts {
		b := dto.GeminiPart{}
		switch p.kind {
		case "thinking":
			if !restored {
				continue
			}
			b.Thought = true
			b.Text = p.text
		case "text":
			b.Text = p.text
		case "call":
			b.FunctionCall = &dto.FunctionCall{ID: p.id, FunctionName: p.name, Arguments: p.args}
			gemini.AttachFunctionCallThoughtSignature(convmeta.OptionsOf(info), &b)
		case "rich":
			parts, err := oairesponses.GeminiContent(ctx, p.args)
			if err != nil {
				return c, err
			}
			c.Parts = append(c.Parts, parts...)
			continue
		case "result":
			if _, ok := p.args.([]any); ok {
				model := convmeta.UpstreamModelName(info)
				b, extra, err := oairesponses.GeminiResult(ctx, map[string]any{"call_id": p.id, "output": p.args}, map[string]string{p.id: p.name}, !strings.HasPrefix(model, "gemini-1.") && !strings.HasPrefix(model, "gemini-2."))
				if err != nil {
					return c, err
				}
				c.Parts = append(c.Parts, b)
				c.Parts = append(c.Parts, extra...)
				continue
			}
			data, ok := p.args.(map[string]any)
			if !ok {
				data = map[string]any{"content": p.args}
			}
			b.FunctionResponse = &dto.GeminiFunctionResponse{Name: p.name, ID: raw(p.id), Response: data}
		case "media":
			b.InlineData, b.FileData = p.media, p.file
			if p.file != nil && strings.HasPrefix(p.file.FileUri, "http") {
				src := dto.ClaudeMediaMessage{Type: "image", Source: &dto.ClaudeMessageSource{Type: "url", Url: p.file.FileUri}}
				data, mime, err := media.ResolveBase64Data(ctx, src.ToFileSource())
				if err != nil {
					return c, err
				}
				b.FileData = nil
				b.InlineData = &dto.GeminiInlineData{Data: data, MimeType: mime}
			}
		default:
			continue
		}
		if restored && p.signature != "" {
			b.ThoughtSignature = raw(p.signature)
		}
		c.Parts = append(c.Parts, b)
	}
	if c.Role == "model" && !restored {
		gemini.AttachFirstTextThoughtSignature(convmeta.OptionsOf(info), c.Parts)
	}
	return c, nil
}
func (t turn) asClaude(restored bool) []dto.ClaudeMediaMessage {
	var result []dto.ClaudeMediaMessage
	for _, p := range t.parts {
		b := dto.ClaudeMediaMessage{Type: p.kind}
		switch p.kind {
		case "text":
			b.SetText(p.text)
		case "thinking":
			if !restored {
				continue
			}
			b.Thinking = &p.text
			b.Signature = p.signature
		case "redacted_thinking":
			if !restored {
				continue
			}
			b.Data = p.signature
		case "call":
			b.Type, b.Id, b.Name, b.Input = "tool_use", p.id, p.name, p.args
		case "result":
			b.Type, b.ToolUseId, b.Content = "tool_result", p.id, p.args
			if _, ok := p.args.(map[string]any); ok {
				b.Content = string(raw(p.args))
			}
		case "media":
			if p.media != nil {
				var reason string
				b, reason = claude.MediaBlock(p.media.Data, p.media.MimeType, false)
				if reason != "" {
					continue
				}
			} else if p.file != nil {
				b.Type = "document"
				if strings.HasPrefix(p.file.MimeType, "image/") {
					b.Type = "image"
				}
				b.Source = &dto.ClaudeMessageSource{Type: "url", Url: p.file.FileUri}
			}
		default:
			continue
		}
		result = append(result, b)
	}
	return result
}
func (t turn) items() ([]any, error) {
	var items []any
	var message map[string]any
	for _, p := range t.parts {
		if p.kind != "text" && p.kind != "media" {
			message = nil
		}
		var contentBlock map[string]any
		switch p.kind {
		case "encrypted":
			if !t.restored {
				continue
			}
			items = append(items, map[string]any{"type": "reasoning", "id": p.id, "encrypted_content": p.signature, "summary": []any{}})
		case "text":
			kind := "input_text"
			if t.role == "assistant" {
				kind = "output_text"
			}
			contentBlock = map[string]any{"type": kind, "text": p.text}
		case "call":
			items = append(items, map[string]any{"type": "function_call", "call_id": p.id, "name": p.name, "arguments": string(raw(p.args))})
		case "result":
			out := p.args
			switch a := p.args.(type) {
			case []any, []dto.ClaudeMediaMessage:
				var err error
				out, err = claudemessages.ToolOutput(a)
				if err != nil {
					return nil, err
				}
			case string:
			default:
				out = string(raw(p.args))
			}
			items = append(items, map[string]any{"type": "function_call_output", "call_id": p.id, "output": out})
		case "media":
			var url, mime string
			if p.media != nil {
				mime = p.media.MimeType
				url = "data:" + mime + ";base64," + p.media.Data
			} else {
				url, mime = p.file.FileUri, p.file.MimeType
			}
			block := map[string]any{"type": "input_image", "image_url": url, "detail": "auto"}
			if p.detail != "" {
				block["detail"] = p.detail
			}
			if !strings.HasPrefix(mime, "image/") {
				block = map[string]any{"type": "input_file", "file_data": url}
				if p.file != nil {
					block = map[string]any{"type": "input_file", "file_url": url}
				}
			}
			contentBlock = block
		}
		if contentBlock != nil {
			if message == nil {
				message = map[string]any{"role": t.role, "content": []any{}}
				items = append(items, message)
			}
			message["content"] = append(message["content"].([]any), contentBlock)
		}
	}
	return items, nil
}
