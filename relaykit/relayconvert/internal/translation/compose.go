package translation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/convdiag"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/media"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/gemini"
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
			if n := len(out.Contents); n > 0 && c.Role == "user" && out.Contents[n-1].Role == "user" && len(c.Parts) > 0 && c.Parts[0].FunctionResponse != nil {
				out.Contents[n-1].Parts = append(out.Contents[n-1].Parts, c.Parts...)
				continue
			}
			if len(c.Parts) > 0 {
				out.Contents = append(out.Contents, c)
			}
		}
		return out, nil
	case Claude:
		out := &dto.ClaudeRequest{Model: r.model, Stream: r.stream, Temperature: r.temperature, TopP: r.topP, TopK: r.topK, MaxTokens: r.limit, StopSequences: r.stops}
		if r.system != "" {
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
					b, err := oairesponses.ClaudeContent(ctx, p.args)
					if err != nil {
						return nil, err
					}
					blocks = append(blocks, b...)
					continue
				}
				if p.kind == "result" {
					if _, ok := r.source.(*dto.OpenAIResponsesRequest); ok {
						p.args = oairesponses.ClaudeResult(ctx, p.args)
					}
				}
				blocks = append(blocks, turn{parts: []part{p}}.asClaude(t.restored)...)
			}
			if len(blocks) > 0 {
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
	for _, t := range r.turns {
		if t.role == "system" || t.role == "developer" {
			if target != Chat {
				if r.system != "" {
					r.system += "\n"
				}
				r.system += t.text("text")
				continue
			}
		}
		if parts, ok := t.recover(info, target); ok {
			t.parts = parts
			t.restored = true
		}
		for j, p := range t.parts {
			if p.kind != "attachment" {
				continue
			}
			b := p.args.(dto.MediaContent)
			src := b.ToFileSource()
			if src == nil {
				continue
			}
			detail := "auto"
			if img := b.GetImageMedia(); img != nil && img.Detail != "" {
				detail = img.Detail
			}
			if target == Responses && src.IsURL() {
				t.parts[j] = part{kind: "media", detail: detail, file: &dto.GeminiFileData{FileUri: src.GetRawData(), MimeType: "image/*"}}
				continue
			}
			data, mime, err := media.ResolveBase64Data(ctx, src)
			if err != nil {
				return nil, err
			}
			if target == Gemini && !gemini.IsSupportedMimeType(mime) {
				return nil, fmt.Errorf("mime type is not supported by Gemini: %s", mime)
			}
			t.parts[j] = part{kind: "media", detail: detail, media: &dto.GeminiInlineData{Data: data, MimeType: mime}}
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
