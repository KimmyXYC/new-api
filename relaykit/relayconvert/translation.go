package relayconvert

import (
	"bytes"
	"context"
	"fmt"
	"reflect"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/translation"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
)

func responsePointer(v any) any {
	value := reflect.ValueOf(v)
	if value.Kind() != reflect.Struct {
		return v
	}
	p := reflect.New(value.Type())
	p.Elem().Set(value)
	return p.Interface()
}
func sourceUsage(info convmeta.Meta, v any) *dto.Usage {
	if g, ok := v.(*dto.GeminiChatResponse); ok {
		return UsageFromGeminiMetadata(g.GetUsageMetadata(), fallbackPromptTokens(info))
	}
	return canonicalUsageFromResponse(v)
}

// Cache boundaries depend on the original ordering of messages and tools.
// Dispatch before the translation engine coalesces adjacent content blocks.
func needsCacheConversion(in any, to types.RelayFormat) bool {
	switch v := in.(type) {
	case *dto.GeneralOpenAIRequest:
		if v.PromptCacheKey != "" || len(v.PromptCacheOptions)+len(v.PromptCacheRetention) > 0 {
			return true
		}
		var marked, richMedia bool
		for _, m := range v.Messages {
			if hasCacheMarker(m.ToolCalls) {
				return true
			}
			if m.Refusal != nil && strings.TrimSpace(m.Role) != m.Role {
				return true
			}
			if m.Content == nil || m.IsStringContent() {
				continue
			}
			parts := m.ContentWithRefusal()
			image := false
			for _, p := range parts {
				if len(p.PromptCacheBreakpoint) > 0 {
					return true
				}
				marked = marked || len(p.CacheControl) > 0
				image = image || p.Type == dto.ContentTypeImageURL
				richMedia = richMedia || p.Type == dto.ContentTypeInputAudio || p.Type == dto.ContentTypeFile
				if p.Type == dto.ContentTypeRefusal && to == types.RelayFormatOpenAIResponses && len(m.ReasoningDetails) == 0 {
					return true
				}
			}
			// Native tool result blocks and opaque JSON must not be flattened.
			if m.Role == "tool" && (to == types.RelayFormatClaude || to == types.RelayFormatOpenAIResponses) && !image && !richMedia {
				return true
			}
			if blocks, ok := m.Content.([]any); ok && len(blocks) > len(parts) && to == types.RelayFormatOpenAIResponses && m.Role != "tool" {
				return true
			}
		}
		// Rich media needs the translator's file/audio diagnostics.
		return marked && !richMedia
	case *dto.OpenAIResponsesRequest:
		return len(v.PromptCacheOptions)+len(v.PromptCacheRetention)+len(v.PromptCacheKey) > 0 || hasCacheMarker(v.Input) || hasCacheMarker(v.Instructions)
	case *dto.ClaudeRequest:
		if v.PromptCacheKey != nil || len(v.CacheControl) > 0 {
			return true
		}
		marked := false
		for _, part := range v.ParseSystem() {
			marked = marked || len(part.CacheControl) > 0
		}
		for _, m := range v.Messages {
			if m.IsStringContent() {
				continue
			}
			parts, err := m.ParseContent()
			if err != nil {
				return true
			}
			for _, part := range parts {
				// Preserve text documents through the translator's document renderer.
				if part.Type == "document" && part.Source != nil && part.Source.Type == "text" {
					return false
				}
				marked = marked || len(part.CacheControl) > 0
				if part.Type == "tool_result" && !part.IsStringContent() {
					data, _ := kitutil.Marshal(part.Content)
					marked = marked || hasCacheMarker(data)
				}
			}
		}
		return marked
	}
	return false
}

func hasCacheMarker(data []byte) bool {
	return bytes.Contains(data, []byte(`"cache_control"`)) || bytes.Contains(data, []byte(`"prompt_cache_breakpoint"`))
}

func composeText(spec TextConverterSpec) TextConverterSpec {
	from, to := spec.From, spec.To
	nativeRequest := spec.Req.Convert
	spec.Req = TextRequestSide{Convert: func(ctx context.Context, info convmeta.Meta, in any) (any, error) {
		in = responsePointer(in)
		if nativeRequest != nil && needsCacheConversion(in, to) {
			return nativeRequest(ctx, info, in)
		}
		return translation.Request(ctx, info, to, in)
	}}

	spec.Resp.StepConverters = nil
	if spec.Resp.ConvertStream != nil || from == types.RelayFormatClaude && to == types.RelayFormatGemini {
		spec.Resp.ConvertStream = func(ctx context.Context, info convmeta.Meta, in any) (any, *dto.Usage, error) {
			in = responsePointer(in)
			u := sourceUsage(info, in)
			out, _, err := translation.Frame(info, from, to, in, u)
			return out, u, err
		}
	}
	if from == types.RelayFormatOpenAI && to == types.RelayFormatClaude {
		spec.Resp.ConvertStream = func(ctx context.Context, info convmeta.Meta, in any) (any, *dto.Usage, error) {
			x, err := asOAIChatStreamResponse(in)
			if err != nil {
				return nil, nil, err
			}
			frames, err := chatClaudeFrame(x, info)
			return frames, canonicalUsageFromResponse(x), err
		}
	}
	spec.Resp.Convert = func(ctx context.Context, info convmeta.Meta, in any) (any, *dto.Usage, error) {
		in = responsePointer(in)
		return translation.Response(info, to, in, sourceUsage(info, in))
	}
	spec.Resp.NewStreamState = func(o ResponseStreamOptions) any {
		return translation.NewStream(from, to, o.ID, o.Model, o.Created, o.IncludeUsage, o.EmitSequenceNumber)
	}
	spec.Resp.ConvertStreamChunk = func(ctx context.Context, info convmeta.Meta, in, state any) ([]any, *dto.Usage, error) {
		if ctx != nil && ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		in = responsePointer(in)
		return state.(*translation.Stream).Chunk(info, in, sourceUsage(info, in))
	}
	spec.Resp.FinalizeStream = func(ctx context.Context, info convmeta.Meta, state any) ([]any, *dto.Usage, error) {
		if ctx != nil && ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		return state.(*translation.Stream).Finalize(info)
	}
	return spec
}
func responsesWriter(v any) (*ChatToResponsesStreamState, bool) {
	if s, ok := v.(*translation.Stream); ok {
		return s.Writer, s.Writer != nil
	}
	w, ok := v.(*ChatToResponsesStreamState)
	return w, ok
}

func compatResponse[T any](info convmeta.Meta, to types.RelayFormat, source any) (*T, *dto.Usage, error) {
	result, err := ConvertResponse(nil, info, to, source)
	if err != nil {
		return nil, nil, err
	}
	out, ok := result.Value.(*T)
	if !ok {
		return nil, nil, fmt.Errorf("unexpected translated response %T", result.Value)
	}
	return out, result.Usage, nil
}

// The legacy frame-at-a-time API has no explicit state parameter. Its Claude
// caller already provides a per-attempt metadata object.
func chatClaudeFrame(in *dto.ChatCompletionsStreamResponse, info convmeta.Meta) ([]*dto.ClaudeResponse, error) {
	if in == nil {
		return nil, nil
	}
	var meta *convmeta.ClaudeConvertInfo
	if info != nil {
		meta = info.EnsureClaudeConvertInfo()
	}
	if meta == nil {
		meta = &convmeta.ClaudeConvertInfo{}
	}
	s, _ := meta.TranslationState.(*translation.Stream)
	if s == nil {
		s = translation.NewStream(types.RelayFormatOpenAI, types.RelayFormatClaude, in.Id, in.Model, in.Created, false, false)
		meta.TranslationState = s
	}
	u := in.Usage
	frames, _, err := s.Chunk(info, in, u)
	if err != nil {
		return nil, err
	}
	out := make([]*dto.ClaudeResponse, 0, len(frames))
	for _, frame := range frames {
		out = append(out, frame.(*dto.ClaudeResponse))
	}
	return out, nil
}

// FinalizeChatClaudeFrame flushes any delayed Claude terminal frames or
// buffered tool calls on the frame-at-a-time OpenAI Chat -> Claude path.
func FinalizeChatClaudeFrame(info convmeta.Meta) ([]*dto.ClaudeResponse, error) {
	if info == nil {
		return nil, nil
	}
	meta := info.EnsureClaudeConvertInfo()
	if meta == nil {
		return nil, nil
	}
	s, _ := meta.TranslationState.(*translation.Stream)
	if s == nil {
		return nil, nil
	}
	if meta.Usage != nil {
		s.SetStreamUsage(meta.Usage)
	}
	frames, _, err := s.Finalize(info)
	if err != nil {
		return nil, err
	}
	out := make([]*dto.ClaudeResponse, 0, len(frames))
	for _, frame := range frames {
		out = append(out, frame.(*dto.ClaudeResponse))
	}
	return out, nil
}
