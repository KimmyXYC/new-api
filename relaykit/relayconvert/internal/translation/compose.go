package translation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/convdiag"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/media"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/gemini"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/QuantumNous/new-api/relaykit/types"
)

func (r request) render(ctx context.Context, info convmeta.Meta, target types.RelayFormat) (any, error) {
	opts := convmeta.OptionsOf(info)
	switch target {
	case Chat:
		return r.chatRequest(ctx, info)
	case Gemini:
		g := dto.GeminiChatGenerationConfig{MaxOutputTokens: r.limit, Temperature: r.temperature, TopP: r.topP, StopSequences: r.stops}
		if r.topK != nil {
			k := float64(*r.topK)
			g.TopK = &k
		}
		if len(r.schema) > 0 {
			model := convmeta.UpstreamModelName(info)
			if model == "" {
				model = r.model
			}
			g.ResponseMimeType = "application/json"
			gemini.ApplyResponseSchema(ctx, &g, raw(map[string]json.RawMessage{"schema": r.schema}), "output_config.format.schema", opts.Gemini.SupportsJSONSchemaModel(model))
		}
		if !r.intent.IsEmpty() {
			rendered, err := reasoning.RenderGemini(convmeta.UpstreamModelName(info), r.intent, r.limit, opts.Gemini.ThinkingAdapterBudgetTokensPercentage)
			if err != nil {
				return nil, reasoning.AsClientError(err)
			}
			convdiag.Add(ctx, rendered.Diagnostics...)
			g.ThinkingConfig = rendered.Config
			if info != nil {
				info.SetReasoningEffort(string(rendered.EffectiveEffort))
			}
		}
		out := &dto.GeminiChatRequest{GenerationConfig: g}
		if r.system != "" {
			out.SystemInstructions = &dto.GeminiChatContent{Parts: []dto.GeminiPart{{Text: r.system}}}
		}
		for _, t := range r.turns {
			c, err := t.asGemini(ctx, info, t.restored)
			if err != nil {
				return nil, err
			}
			if _, responses := r.source.(*dto.OpenAIResponsesRequest); responses && !t.restored && t.hasCall() {
				slices.SortStableFunc(c.Parts, func(a, b dto.GeminiPart) int {
					if a.FunctionCall != nil && b.FunctionCall == nil {
						return -1
					}
					if a.FunctionCall == nil && b.FunctionCall != nil {
						return 1
					}
					return 0
				})
			}
			if len(c.Parts) == 0 {
				continue
			}
			if n := len(out.Contents); n > 0 && out.Contents[n-1].Role == c.Role {
				prev := &out.Contents[n-1]
				prevHasFuncResp := len(prev.Parts) > 0 && prev.Parts[0].FunctionResponse != nil
				curHasFuncResp := c.Parts[0].FunctionResponse != nil
				if c.Role == "model" || prevHasFuncResp == curHasFuncResp {
					prev.Parts = append(prev.Parts, c.Parts...)
					continue
				}
			}
			out.Contents = append(out.Contents, c)
		}
		return out, nil
	case Claude:
		out := &dto.ClaudeRequest{Model: r.model, Stream: r.stream, Temperature: r.temperature, TopP: r.topP, TopK: r.topK, MaxTokens: r.limit, StopSequences: r.stops}
		if len(r.systemBlocks) > 0 {
			var sysBlocks []dto.ClaudeMediaMessage
			for _, sb := range r.systemBlocks {
				if sb.text == "" {
					continue
				}
				text := sb.text
				sysBlocks = append(sysBlocks, dto.ClaudeMediaMessage{Type: "text", Text: &text, CacheControl: sb.cacheControl})
			}
			if len(sysBlocks) > 0 {
				out.System = sysBlocks
			}
		} else if r.system != "" {
			out.System = []dto.ClaudeMediaMessage{{Type: "text", Text: &r.system}}
		}
		if out.MaxTokens == nil || *out.MaxTokens == 0 {
			out.MaxTokens = nil
			if n, ok := opts.Claude.DefaultMaxTokensFor(r.model); ok && n >= 0 {
				v := uint(n)
				out.MaxTokens = &v
			}
		}
		if len(r.schema) > 0 {
			out.OutputConfig = raw(map[string]any{"format": map[string]any{"type": "json_schema", "schema": r.schema}})
		}
		if err := claude.ApplyReasoning(ctx, out, info, r.intent, true); err != nil {
			return nil, err
		}
		for _, t := range r.turns {
			var blocks []dto.ClaudeMediaMessage
			for _, p := range t.parts {
				if p.kind == "rich" {
					b, err := oairesponses.ClaudeContent(ctx, p.args, t.role)
					if err != nil {
						return nil, err
					}
					blocks = append(blocks, b...)
					continue
				}
				if p.kind == "result" {
					if _, ok := r.source.(*dto.OpenAIResponsesRequest); ok {
						var err error
						p.args, err = oairesponses.ClaudeResult(ctx, p.id, p.args)
						if err != nil {
							return nil, err
						}
					}
				}
				blocks = append(blocks, turn{parts: []part{p}}.asClaude(t.restored)...)
			}
			if len(blocks) > 0 {
				if n := len(out.Messages); n > 0 && out.Messages[n-1].Role == t.role {
					if prev, ok := out.Messages[n-1].Content.([]dto.ClaudeMediaMessage); ok {
						prevToolOnly := isClaudeToolResultOnly(prev)
						curToolOnly := isClaudeToolResultOnly(blocks)
						if t.role == "assistant" || prevToolOnly == curToolOnly {
							out.Messages[n-1].Content = append(prev, blocks...)
							continue
						}
					}
				}
				out.Messages = append(out.Messages, dto.ClaudeMessage{Role: t.role, Content: blocks})
			}
		}
		if out.MaxTokens == nil {
			return nil, claude.ErrMissingMaxTokens
		}
		if len(out.Messages) > 0 && out.Messages[0].Role != "user" {
			out.Messages = append([]dto.ClaudeMessage{{Role: "user", Content: "..."}}, out.Messages...)
		}
		return out, nil
	case Responses:
		out := &dto.OpenAIResponsesRequest{Model: r.model, Stream: r.stream, Temperature: r.temperature, TopP: r.topP, MaxOutputTokens: r.limit}
		if r.system != "" {
			out.Instructions = raw(r.system)
		}
		if len(r.schema) > 0 {
			out.Text = raw(map[string]any{"format": map[string]any{"type": "json_schema", "name": "response", "schema": r.schema}})
		}
		if info != nil && !r.intent.IsEmpty() {
			info.SetReasoningEffort(string(reasoning.EffectiveEffort(r.intent)))
		}
		if err := reasoning.ApplyToOpenAIResponses(out, r.intent); err != nil {
			return nil, err
		}
		items := []any{}
		for _, t := range r.turns {
			next, err := t.items()
			if err != nil {
				return nil, err
			}
			items = append(items, next...)
		}
		out.Input = raw(items)
		return out, nil
	}
	return nil, fmt.Errorf("unsupported target %s", target)
}

// Request restores signed assistant content before rendering. Client input and
// tool results always come from the current request.
func Request(ctx context.Context, info convmeta.Meta, target types.RelayFormat, in any) (any, error) {
	r, err := read(ctx, info, in)
	if err != nil {
		return nil, err
	}
	if _, ok := in.(*dto.GeminiChatRequest); !ok && r.model == "" && (target == Responses || target == Chat && r.stream == nil) {
		if _, claude := in.(*dto.ClaudeRequest); !claude || target == Responses {
			return nil, errors.New("model is required")
		}
	}
	r.pair(ctx)
	turns := r.turns[:0]
	seenConversation := false
	for _, t := range r.turns {
		if t.role == "system" || t.role == "developer" {
			if !seenConversation && target != Chat {
				prevSystem := r.system
				if r.system != "" {
					r.system += "\n"
				}
				r.system += t.text("text")
				hasCC := false
				for _, p := range t.parts {
					if len(p.cacheControl) > 0 {
						hasCC = true
						break
					}
				}
				if hasCC && len(r.systemBlocks) == 0 && prevSystem != "" {
					r.systemBlocks = append(r.systemBlocks, part{kind: "text", text: prevSystem})
				}
				if hasCC || len(r.systemBlocks) > 0 {
					r.systemBlocks = append(r.systemBlocks, t.parts...)
				}
				continue
			}
			if seenConversation && (target == Claude || target == Gemini) {
				t.role = "user"
			}
		} else {
			seenConversation = true
		}
		if parts, ok := t.recover(info, target); ok {
			t.parts = parts
			t.restored = true
		}
		for j, p := range t.parts {
			if p.kind == "result" && target != Chat {
				if items, ok := p.args.([]any); ok && isChatToolOutputItems(items) {
					text, resolvedMedia, err := resolveChatToolResultParts(ctx, target, items)
					if err != nil {
						return nil, err
					}
					t.parts[j].args = text
					t.parts[j].resultMedia = append(t.parts[j].resultMedia, resolvedMedia...)
				}
				continue
			}
			if p.kind != "attachment" {
				continue
			}
			b := p.args.(dto.MediaContent)
			if b.Type == dto.ContentTypeInputAudio {
				if audio := b.GetInputAudio(); audio != nil && audio.Data != "" {
					if target == Claude {
						convdiag.Add(ctx, types.ConversionDiagnostic{Code: "unsupported_audio_input", Message: "Anthropic Messages does not support audio input", Severity: types.ConversionDiagnosticWarning})
						t.parts[j] = part{}
						continue
					}
					t.parts[j] = part{kind: "media", media: &dto.GeminiInlineData{Data: audio.Data, MimeType: audioMime(audio.Format)}, cacheControl: p.cacheControl}
					continue
				}
			}
			if b.Type == dto.ContentTypeFile {
				if f := b.GetFile(); f != nil && f.FileId != "" && f.FileData == "" {
					if target == Claude || target == Gemini {
						convdiag.Add(ctx, types.ConversionDiagnostic{Code: "unsupported_file_id", Message: fmt.Sprintf("%s does not support OpenAI file_id references", target), Severity: types.ConversionDiagnosticWarning})
						t.parts[j] = part{}
						continue
					}
					t.parts[j] = part{kind: "file_ref", id: f.FileId, name: f.FileName, cacheControl: p.cacheControl}
					continue
				}
			}
			src := b.ToFileSource()
			if src == nil {
				continue
			}
			detail := "auto"
			if img := b.GetImageMedia(); img != nil && img.Detail != "" {
				detail = img.Detail
			}
			fileName := ""
			if f := b.GetFile(); f != nil {
				fileName = f.FileName
			}
			if target == Responses && src.IsURL() {
				t.parts[j] = part{kind: "media", detail: detail, name: fileName, file: &dto.GeminiFileData{FileUri: src.GetRawData(), MimeType: "image/*"}, cacheControl: p.cacheControl}
				continue
			}
			data, mime, err := media.ResolveBase64Data(ctx, src)
			if err != nil {
				return nil, err
			}
			if target == Gemini && !gemini.IsSupportedMimeType(mime) {
				return nil, fmt.Errorf("mime type is not supported by Gemini: %s", mime)
			}
			t.parts[j] = part{kind: "media", detail: detail, name: fileName, media: &dto.GeminiInlineData{Data: data, MimeType: mime}, cacheControl: p.cacheControl}
		}
		if len(t.parts) > 0 {
			turns = append(turns, t)
		}
	}
	r.turns = turns
	if _, ok := in.(*dto.OpenAIResponsesRequest); ok && (target == Claude || target == Gemini) {
		end := len(turns)
		for end > 0 && turns[end-1].role == "assistant" && !turns[end-1].hasCall() {
			end--
		}
		if end > 0 && end < len(turns) {
			r.turns = turns[:end]
			convdiag.Add(ctx, types.ConversionDiagnostic{Code: "trailing_assistant_omitted", Path: "input", Message: "Omitted trailing assistant text to prevent prefill", Severity: types.ConversionDiagnosticWarning})
		}
	}
	out, err := r.render(ctx, info, target)
	if err != nil {
		return nil, err
	}
	if err := r.applyOptions(ctx, info, out); err != nil {
		return nil, err
	}
	return out, nil
}
func (t turn) hasCall() bool {
	for _, p := range t.parts {
		if p.kind == "call" {
			return true
		}
	}
	return false
}

func isClaudeToolResultOnly(blocks []dto.ClaudeMediaMessage) bool {
	if len(blocks) == 0 {
		return false
	}
	for _, b := range blocks {
		if b.Type != "tool_result" {
			return false
		}
	}
	return true
}

func isChatToolOutputItems(items []any) bool {
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		switch m["type"] {
		case dto.ContentTypeImageURL, dto.ContentTypeInputAudio, dto.ContentTypeFile:
			return true
		}
	}
	return false
}

func resolveChatToolResultParts(ctx context.Context, target types.RelayFormat, items []any) (string, []part, error) {
	var texts []string
	var resolved []part
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			if s, ok := item.(string); ok && s != "" {
				texts = append(texts, s)
			}
			continue
		}
		kind, _ := m["type"].(string)
		if kind == "text" {
			if s, _ := m["text"].(string); s != "" {
				texts = append(texts, s)
			}
			continue
		}
		var b dto.MediaContent
		if err := kitutil.Unmarshal(raw(m), &b); err != nil {
			continue
		}
		if b.Type == dto.ContentTypeInputAudio {
			if audio := b.GetInputAudio(); audio != nil && audio.Data != "" {
				if target == Claude {
					convdiag.Add(ctx, types.ConversionDiagnostic{Code: "unsupported_audio_input", Message: "Anthropic Messages does not support audio input", Severity: types.ConversionDiagnosticWarning})
					continue
				}
				resolved = append(resolved, part{kind: "media", media: &dto.GeminiInlineData{Data: audio.Data, MimeType: audioMime(audio.Format)}})
			}
			continue
		}
		if b.Type == dto.ContentTypeFile {
			if f := b.GetFile(); f != nil && f.FileId != "" && f.FileData == "" {
				if target == Claude || target == Gemini {
					convdiag.Add(ctx, types.ConversionDiagnostic{Code: "unsupported_file_id", Message: fmt.Sprintf("%s does not support OpenAI file_id references", target), Severity: types.ConversionDiagnosticWarning})
					continue
				}
				resolved = append(resolved, part{kind: "file_ref", id: f.FileId, name: f.FileName})
				continue
			}
		}
		src := b.ToFileSource()
		if src == nil {
			continue
		}
		detail := "auto"
		if img := b.GetImageMedia(); img != nil && img.Detail != "" {
			detail = img.Detail
		}
		fileName := ""
		if f := b.GetFile(); f != nil {
			fileName = f.FileName
		}
		if target == Responses && src.IsURL() {
			resolved = append(resolved, part{kind: "media", detail: detail, name: fileName, file: &dto.GeminiFileData{FileUri: src.GetRawData(), MimeType: "image/*"}})
			continue
		}
		data, mime, err := media.ResolveBase64Data(ctx, src)
		if err != nil {
			return "", nil, err
		}
		if target == Gemini && !gemini.IsSupportedMimeType(mime) {
			return "", nil, fmt.Errorf("mime type is not supported by Gemini: %s", mime)
		}
		resolved = append(resolved, part{kind: "media", detail: detail, name: fileName, media: &dto.GeminiInlineData{Data: data, MimeType: mime}})
	}
	return strings.Join(texts, "\n"), resolved, nil
}
