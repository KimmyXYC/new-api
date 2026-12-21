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
	systemBlocks      []part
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
			rawContent := item["content"]
			if len(rawContent) == 0 || string(rawContent) == "null" {
				break
			}
			if kitutil.GetJsonType(rawContent) == "string" {
				if text := str(rawContent); text != "" {
					t.add(part{kind: "text", text: text})
				}
				break
			}
			var content any
			if err := kitutil.Unmarshal(rawContent, &content); err != nil {
				return err
			}
			if role == "assistant" || role == "system" || role == "developer" {
				var blocks []dto.ResponsesOutputContent
				if err := kitutil.Unmarshal(rawContent, &blocks); err != nil {
					return err
				}
				for _, b := range blocks {
					if b.Type == "refusal" {
						refusal := b.Refusal
						if refusal == "" {
							refusal = b.Text
						}
						if refusal != "" {
							t.add(part{kind: "refusal", text: refusal})
						}
						continue
					}
					t.add(part{kind: "text", text: b.Text})
				}
			} else {
				t.add(part{kind: "rich", args: content})
			}
		case "function_call_output", "custom_tool_call_output":
			t.role = "user"
			var out any
			_ = kitutil.Unmarshal(item["output"], &out)
			resPart := part{kind: "result", id: str(item["call_id"]), args: out, isError: str(item["status"]) == "incomplete"}
			if kind == "custom_tool_call_output" {
				resPart.custom = "custom"
			}
			t.add(resPart)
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
							t.add(part{kind: "text", text: b.Text, cacheControl: b.CacheControl})
						} else {
							t.add(part{kind: "attachment", args: b, cacheControl: b.CacheControl})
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
			for _, p := range t.parts {
				if len(p.cacheControl) > 0 {
					r.systemBlocks = t.parts
					break
				}
			}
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
		case "refusal":
			b.Text = p.text
		case "doc_text":
			b.Text = formatDocText(p)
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
			model := convmeta.UpstreamModelName(info)
			embedMedia := !strings.HasPrefix(model, "gemini-1.") && !strings.HasPrefix(model, "gemini-2.")
			if items, ok := p.args.([]any); ok && isResponsesToolOutputItems(items) {
				resPart, extra, err := oairesponses.GeminiResult(ctx, map[string]any{"call_id": p.id, "output": p.args}, map[string]string{p.id: p.name}, embedMedia)
				if err != nil {
					return c, err
				}
				if p.isError && resPart.FunctionResponse != nil {
					resPart.FunctionResponse.Response = wrapGeminiErrorResponse(resPart.FunctionResponse.Response)
				}
				c.Parts = append(c.Parts, resPart)
				c.Parts = append(c.Parts, extra...)
				continue
			}
			var texts []string
			var inlineParts []dto.GeminiPart
			var liftedParts []dto.GeminiPart
			if len(p.resultMedia) > 0 {
				for _, mp := range p.resultMedia {
					if mp.media != nil {
						inlineParts = append(inlineParts, dto.GeminiPart{InlineData: mp.media})
					} else if mp.file != nil {
						liftedParts = append(liftedParts, dto.GeminiPart{FileData: mp.file})
					}
				}
			}
			var data map[string]any
			if items, ok := p.args.([]any); ok {
				extractedTexts, extractedInline, extractedLifted, err := extractMultimodalToolResultForGemini(ctx, items)
				if err != nil {
					return c, err
				}
				texts = append(texts, extractedTexts...)
				inlineParts = append(inlineParts, extractedInline...)
				liftedParts = append(liftedParts, extractedLifted...)
				joined := strings.Join(texts, "\n")
				if joined != "" {
					data = map[string]any{"content": joined}
				} else {
					data = map[string]any{"content": ""}
				}
			} else if existing, ok := p.args.(map[string]any); ok {
				data = existing
			} else {
				data = map[string]any{"content": p.args}
			}
			if p.isError {
				data = wrapGeminiErrorResponse(data)
			}
			b.FunctionResponse = &dto.GeminiFunctionResponse{Name: p.name, ID: raw(p.id), Response: data}
			if len(inlineParts) > 0 {
				if embedMedia {
					b.FunctionResponse.Parts = raw(inlineParts)
				} else {
					liftedParts = append(inlineParts, liftedParts...)
				}
			}
			if restored && p.signature != "" {
				b.ThoughtSignature = raw(p.signature)
			}
			c.Parts = append(c.Parts, b)
			c.Parts = append(c.Parts, liftedParts...)
			continue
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
		b := dto.ClaudeMediaMessage{Type: p.kind, CacheControl: p.cacheControl}
		switch p.kind {
		case "text":
			b.SetText(p.text)
			b.Citations = p.citations
		case "refusal":
			b.Type = "text"
			b.SetText(p.text)
		case "doc_text":
			b.Type = "document"
			mediaType := p.custom
			if mediaType == "" {
				mediaType = "text/plain"
			}
			b.Source = &dto.ClaudeMessageSource{Type: "text", MediaType: mediaType, Data: p.text}
			b.Title = p.docTitle
			b.Context = p.docContext
			b.Citations = p.citations
		case "native_block":
			if !restored || len(p.raw) == 0 {
				continue
			}
			if err := kitutil.Unmarshal(p.raw, &b); err != nil {
				continue
			}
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
			if p.isError {
				v := true
				b.IsError = &v
			}
			if len(p.resultMedia) > 0 {
				var blocks []dto.ClaudeMediaMessage
				if text := toolResultText(p.args); text != "" {
					tb := dto.ClaudeMediaMessage{Type: "text"}
					tb.SetText(text)
					blocks = append(blocks, tb)
				}
				blocks = append(blocks, turn{parts: p.resultMedia}.asClaude(false)...)
				b.Content = blocks
			} else if _, ok := p.args.(map[string]any); ok {
				b.Content = string(raw(p.args))
			}
		case "media":
			if p.media != nil {
				var reason string
				b, reason = claude.MediaBlock(p.media.Data, p.media.MimeType, false)
				if reason != "" {
					continue
				}
				b.CacheControl = p.cacheControl
			} else if p.file != nil {
				b.Type = "document"
				if strings.HasPrefix(p.file.MimeType, "image/") {
					b.Type = "image"
				}
				b.Source = &dto.ClaudeMessageSource{Type: "url", Url: p.file.FileUri}
			}
			b.Title = p.docTitle
			b.Context = p.docContext
			b.Citations = p.citations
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
		if p.kind != "text" && p.kind != "media" && p.kind != "doc_text" && p.kind != "file_ref" && p.kind != "refusal" {
			message = nil
		}
		var contentBlock map[string]any
		switch p.kind {
		case "native_block":
			if !t.restored || len(p.raw) == 0 {
				continue
			}
			var native any
			if err := kitutil.Unmarshal(p.raw, &native); err == nil && native != nil {
				items = append(items, native)
			}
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
		case "refusal":
			contentBlock = map[string]any{"type": "refusal", "refusal": p.text}
		case "doc_text":
			kind := "input_text"
			if t.role == "assistant" {
				kind = "output_text"
			}
			contentBlock = map[string]any{"type": kind, "text": formatDocText(p)}
		case "file_ref":
			block := map[string]any{"type": "input_file", "file_id": p.id}
			if p.name != "" {
				block["filename"] = p.name
			}
			contentBlock = block
		case "call":
			items = append(items, map[string]any{"type": "function_call", "call_id": p.id, "name": p.name, "arguments": string(raw(p.args))})
		case "result":
			out := p.args
			if len(p.resultMedia) > 0 {
				var blocks []any
				if text := toolResultText(p.args); text != "" {
					blocks = append(blocks, map[string]any{"type": "input_text", "text": text})
				}
				for _, mp := range p.resultMedia {
					if block := mediaToResponsesBlock(mp); block != nil {
						blocks = append(blocks, block)
					}
				}
				out = blocks
			} else {
				switch a := p.args.(type) {
				case []any, []dto.ClaudeMediaMessage:
					var err error
					out, err = claudeOrResponsesToolOutput(a)
					if err != nil {
						return nil, err
					}
				case string:
				default:
					out = string(raw(p.args))
				}
			}
			itemType := "function_call_output"
			if p.custom == "custom" {
				itemType = "custom_tool_call_output"
			}
			item := map[string]any{"type": itemType, "call_id": p.id, "output": out}
			if p.isError {
				item["status"] = "incomplete"
			}
			items = append(items, item)
		case "media":
			contentBlock = mediaToResponsesBlock(p)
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

func mediaToResponsesBlock(p part) map[string]any {
	if p.kind == "file_ref" {
		block := map[string]any{"type": "input_file", "file_id": p.id}
		if p.name != "" {
			block["filename"] = p.name
		}
		return block
	}
	var url, mime string
	if p.media != nil {
		mime = p.media.MimeType
		if strings.HasPrefix(strings.ToLower(mime), "audio/") {
			return map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": p.media.Data, "format": audioFormatFromMime(mime)}}
		}
		url = "data:" + mime + ";base64," + p.media.Data
	} else if p.file != nil {
		url, mime = p.file.FileUri, p.file.MimeType
	} else {
		return nil
	}
	if strings.HasPrefix(mime, "image/") {
		block := map[string]any{"type": "input_image", "image_url": url, "detail": "auto"}
		if p.detail != "" {
			block["detail"] = p.detail
		}
		return block
	}
	block := map[string]any{"type": "input_file", "file_data": url}
	if p.file != nil {
		block = map[string]any{"type": "input_file", "file_url": url}
	}
	if p.name != "" {
		block["filename"] = p.name
	}
	return block
}

func toolResultText(args any) string {
	switch v := args.(type) {
	case string:
		return v
	case map[string]any:
		if len(v) == 0 {
			return ""
		}
		return string(raw(v))
	case nil:
		return ""
	default:
		return string(raw(v))
	}
}

func wrapGeminiErrorResponse(data map[string]any) map[string]any {
	if data == nil {
		return map[string]any{"error": ""}
	}
	if _, hasErr := data["error"]; hasErr {
		return data
	}
	if len(data) == 1 && data["content"] != nil {
		return map[string]any{"error": data["content"]}
	}
	return map[string]any{"error": data}
}

func isResponsesToolOutputItems(items []any) bool {
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		switch m["type"] {
		case "input_text", "input_image", "input_file":
			return true
		case "text", "image", "document", "image_url", "input_audio", "file":
			return false
		}
	}
	return false
}

func claudeOrResponsesToolOutput(content any) (any, error) {
	var blocks []dto.ClaudeMediaMessage
	if err := kitutil.Unmarshal(raw(content), &blocks); err != nil {
		return claudemessages.ToolOutput(content)
	}
	hasSpecialDoc := false
	for _, b := range blocks {
		if b.Type == "document" && b.Source != nil && (b.Source.Type == "text" || b.Source.Type == "url") {
			hasSpecialDoc = true
			break
		}
	}
	if !hasSpecialDoc {
		return claudemessages.ToolOutput(content)
	}
	parts := make([]map[string]any, 0, len(blocks))
	for _, b := range blocks {
		switch b.Type {
		case "text", "input_text":
			parts = append(parts, map[string]any{"type": "input_text", "text": b.GetText()})
		case "document":
			if b.Source == nil {
				continue
			}
			switch b.Source.Type {
			case "text":
				data, _ := b.Source.Data.(string)
				parts = append(parts, map[string]any{"type": "input_text", "text": formatDocText(part{text: data, docTitle: b.Title})})
			case "url":
				if b.Source.Url != "" {
					parts = append(parts, map[string]any{"type": "input_file", "file_url": b.Source.Url})
				}
			default:
				data, _ := b.Source.Data.(string)
				if data != "" {
					mime := b.Source.MediaType
					if mime == "" {
						mime = "application/pdf"
					}
					parts = append(parts, map[string]any{"type": "input_file", "file_data": "data:" + mime + ";base64," + data})
				}
			}
		case "image":
			if b.Source == nil {
				continue
			}
			url := b.Source.Url
			if url == "" {
				if data, _ := b.Source.Data.(string); data != "" {
					mime := b.Source.MediaType
					if mime == "" {
						mime = "image/png"
					}
					url = "data:" + mime + ";base64," + data
				}
			}
			if url != "" {
				parts = append(parts, map[string]any{"type": "input_image", "image_url": url, "detail": "auto"})
			}
		}
	}
	if len(parts) == 0 {
		return claudemessages.ToolOutput(content)
	}
	return parts, nil
}

func extractMultimodalToolResultForGemini(ctx context.Context, items []any) ([]string, []dto.GeminiPart, []dto.GeminiPart, error) {
	var texts []string
	var inlineParts []dto.GeminiPart
	var liftedParts []dto.GeminiPart
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			if s, ok := item.(string); ok && s != "" {
				texts = append(texts, s)
			}
			continue
		}
		kind, _ := m["type"].(string)
		switch kind {
		case "text":
			if s, _ := m["text"].(string); s != "" {
				texts = append(texts, s)
			}
		case "image", "document":
			var block dto.ClaudeMediaMessage
			if err := kitutil.Unmarshal(raw(m), &block); err != nil || block.Source == nil {
				continue
			}
			if kind == "document" && block.Source.Type == "text" {
				if s, _ := block.Source.Data.(string); s != "" {
					texts = append(texts, formatDocText(part{text: s, docTitle: block.Title}))
				}
				continue
			}
			if block.Source.Type == "url" {
				data, mime, err := media.ResolveBase64Data(ctx, block.ToFileSource())
				if err != nil {
					return nil, nil, nil, err
				}
				liftedParts = append(liftedParts, dto.GeminiPart{InlineData: &dto.GeminiInlineData{Data: data, MimeType: mime}})
				continue
			}
			data, _ := block.Source.Data.(string)
			inline := dto.GeminiPart{InlineData: &dto.GeminiInlineData{Data: data, MimeType: block.Source.MediaType}}
			if kind == "document" {
				liftedParts = append(liftedParts, inline)
			} else {
				inlineParts = append(inlineParts, inline)
			}
		case "image_url", "input_audio", "file":
			var mc dto.MediaContent
			if err := kitutil.Unmarshal(raw(m), &mc); err != nil {
				continue
			}
			if kind == "input_audio" {
				if audio := mc.GetInputAudio(); audio != nil && audio.Data != "" {
					inlineParts = append(inlineParts, dto.GeminiPart{InlineData: &dto.GeminiInlineData{Data: audio.Data, MimeType: audioMime(audio.Format)}})
				}
				continue
			}
			if src := mc.ToFileSource(); src != nil {
				data, mime, err := media.ResolveBase64Data(ctx, src)
				if err != nil {
					return nil, nil, nil, err
				}
				inlineParts = append(inlineParts, dto.GeminiPart{InlineData: &dto.GeminiInlineData{Data: data, MimeType: mime}})
			}
		}
	}
	return texts, inlineParts, liftedParts, nil
}
