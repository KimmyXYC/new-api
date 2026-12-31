package translation

import (
	"context"
	"errors"
	"fmt"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/claude_messages"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/convdiag"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/gemini_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/gemini"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/QuantumNous/new-api/relaykit/types"
	"math"
	"strings"
)

// The google extension has its own spelling and validation rules. Apply it
// before suffix resolution so a supplied false or zero remains explicit.
func googleOptions(textRequest *dto.GeneralOpenAIRequest, geminiRequest *dto.GeminiChatRequest) error {

	if len(textRequest.ExtraBody) > 0 {
		var extraBody map[string]any
		if err := kitutil.Unmarshal(textRequest.ExtraBody, &extraBody); err != nil {
			return fmt.Errorf("invalid extra body: %w", err)
		}

		if googleBody, ok := extraBody["google"].(map[string]any); ok {
			if _, hasErrorParam := googleBody["thinkingConfig"]; hasErrorParam {
				return errors.New("extra_body.google.thinkingConfig is not supported, use extra_body.google.thinking_config instead")
			}

			if thinkingConfig, ok := googleBody["thinking_config"].(map[string]any); ok {
				if _, hasErrorParam := thinkingConfig["thinkingBudget"]; hasErrorParam {
					return errors.New("extra_body.google.thinking_config.thinkingBudget is not supported, use extra_body.google.thinking_config.thinking_budget instead")
				}
				var hasThinkingConfig bool
				var tempThinkingConfig dto.GeminiThinkingConfig

				if thinkingBudget, exists := thinkingConfig["thinking_budget"]; exists {
					v, ok := thinkingBudget.(float64)
					maxInt := int(^uint(0) >> 1)
					if !ok || math.IsNaN(v) || math.IsInf(v, 0) || math.Trunc(v) != v || v > float64(maxInt) || v < float64(-maxInt-1) {
						return errors.New("extra_body.google.thinking_config.thinking_budget must be an integer")
					}
					budgetInt := int(v)
					tempThinkingConfig.ThinkingBudget = kitutil.GetPointer(budgetInt)
					hasThinkingConfig = true
				}

				if includeThoughts, exists := thinkingConfig["include_thoughts"]; exists {
					if v, ok := includeThoughts.(bool); ok {
						tempThinkingConfig.IncludeThoughts = kitutil.GetPointer(v)
						hasThinkingConfig = true
					} else {
						return errors.New("extra_body.google.thinking_config.include_thoughts must be a boolean")
					}
				}
				if thinkingLevel, exists := thinkingConfig["thinking_level"]; exists {
					if v, ok := thinkingLevel.(string); ok {
						tempThinkingConfig.ThinkingLevel = v
						hasThinkingConfig = true
					} else {
						return errors.New("extra_body.google.thinking_config.thinking_level must be a string")
					}
				}

				if hasThinkingConfig {
					geminiRequest.GenerationConfig.ThinkingConfig = &tempThinkingConfig
				}
			}

			if _, hasErrorParam := googleBody["imageConfig"]; hasErrorParam {
				return errors.New("extra_body.google.imageConfig is not supported, use extra_body.google.image_config instead")
			}

			if imageConfig, ok := googleBody["image_config"].(map[string]any); ok {
				if _, hasErrorParam := imageConfig["aspectRatio"]; hasErrorParam {
					return errors.New("extra_body.google.image_config.aspectRatio is not supported, use extra_body.google.image_config.aspect_ratio instead")
				}
				if _, hasErrorParam := imageConfig["imageSize"]; hasErrorParam {
					return errors.New("extra_body.google.image_config.imageSize is not supported, use extra_body.google.image_config.image_size instead")
				}

				geminiImageConfig := make(map[string]any)
				if aspectRatio, ok := imageConfig["aspect_ratio"]; ok {
					geminiImageConfig["aspectRatio"] = aspectRatio
				}
				if imageSize, ok := imageConfig["image_size"]; ok {
					geminiImageConfig["imageSize"] = imageSize
				}

				if len(geminiImageConfig) > 0 {
					imageConfigBytes, err := kitutil.Marshal(geminiImageConfig)
					if err != nil {
						return fmt.Errorf("failed to marshal image_config: %w", err)
					}
					geminiRequest.GenerationConfig.ImageConfig = imageConfigBytes
				}
			}
		}
	}
	return nil
}

func (r request) chatRequest(ctx context.Context, info convmeta.Meta) (*dto.GeneralOpenAIRequest, error) {
	v := &dto.GeneralOpenAIRequest{Model: r.model, Temperature: r.temperature, TopK: r.topK, TopP: r.topP, Stream: r.stream, MaxTokens: r.limit}
	if len(r.stops) == 1 {
		v.Stop = r.stops[0]
	} else if len(r.stops) > 1 {
		v.Stop = r.stops
	}
	if err := reasoning.ApplyToOpenAIChat(v, r.intent); err != nil {
		return nil, err
	}
	if info != nil && !r.intent.IsEmpty() {
		info.SetReasoningEffort(string(reasoning.EffectiveEffort(r.intent)))
	}
	switch src := r.source.(type) {
	case *dto.OpenAIResponsesRequest:
		v.StreamOptions = src.StreamOptions
		v.MaxCompletionTokens, v.MaxTokens = r.limit, nil
		v.TopLogProbs, v.User, v.Store, v.Metadata, v.SafetyIdentifier = src.TopLogProbs, src.User, src.Store, src.Metadata, src.SafetyIdentifier
		v.PromptCacheRetention, v.PromptCacheKey = src.PromptCacheRetention, str(src.PromptCacheKey)
		v.EnableThinking, v.ThinkingBudget = src.EnableThinking, src.ThinkingBudget
		if src.ServiceTier != "" {
			v.ServiceTier = raw(src.ServiceTier)
		}
		var err error
		v.ResponseFormat, err = oairesponses.RequestTextToChatResponseFormat(src.Text)
		if err != nil {
			return nil, err
		}
		if len(src.FrequencyPenalty) > 0 {
			if err := kitutil.Unmarshal(src.FrequencyPenalty, &v.FrequencyPenalty); err != nil {
				return nil, fmt.Errorf("invalid frequency_penalty: %w", err)
			}
		}
		if len(src.PresencePenalty) > 0 {
			if err := kitutil.Unmarshal(src.PresencePenalty, &v.PresencePenalty); err != nil {
				return nil, fmt.Errorf("invalid presence_penalty: %w", err)
			}
		}
	case *dto.ClaudeRequest:
		if convmeta.OptionsOf(info).OpenRouterDialect {
			if effort := src.GetEfforts(); effort != "" {
				v.Verbosity = raw(effort)
			}
			if !r.intent.IsEmpty() {
				enabled := r.intent.Mode != reasoning.ModeDisabled && r.intent.Effort != reasoning.EffortNone
				cfg := map[string]any{"enabled": enabled}
				if enabled && r.intent.BudgetTokens != nil && r.intent.Mode != reasoning.ModeAdaptive {
					cfg["max_tokens"] = r.intent.BudgetTokens
				} else if enabled {
					cfg["effort"] = reasoning.EffectiveEffort(r.intent)
				}
				v.Reasoning = raw(cfg)
				v.ReasoningEffort = ""
			}
		} else if info != nil && strings.HasSuffix(info.GetOriginModelName(), "-thinking") && !strings.HasSuffix(v.Model, "-thinking") {
			v.Model += "-thinking"
		}
	case *dto.GeminiChatRequest:
		v.N = src.GenerationConfig.CandidateCount
	}
	if len(r.systemBlocks) > 0 {
		var sysContent []dto.MediaContent
		for _, sb := range r.systemBlocks {
			if sb.text == "" {
				continue
			}
			sysContent = append(sysContent, dto.MediaContent{Type: "text", Text: sb.text, CacheControl: sb.cacheControl})
		}
		if len(sysContent) > 0 {
			msg := dto.Message{Role: "system"}
			msg.SetMediaContent(sysContent)
			v.Messages = append(v.Messages, msg)
		}
	} else if r.system != "" {
		v.Messages = append(v.Messages, dto.Message{Role: "system", Content: r.system})
	}
	for _, t := range r.turns {
		m := dto.Message{Role: t.role}
		var calls []dto.ToolCallRequest
		var content []dto.MediaContent
		for _, p := range t.parts {
			switch p.kind {
			case "encrypted":
				if t.restored {
					m.ReasoningDetails = details(p.signature)
				}
			case "text":
				content = append(content, dto.MediaContent{Type: "text", Text: p.text, CacheControl: p.cacheControl})
			case "refusal":
				refusal := p.text
				m.Refusal = &refusal
			case "doc_text":
				content = append(content, dto.MediaContent{Type: "text", Text: formatDocText(p), CacheControl: p.cacheControl})
			case "file_ref":
				content = append(content, dto.MediaContent{Type: dto.ContentTypeFile, File: &dto.MessageFile{FileId: p.id, FileName: p.name}, CacheControl: p.cacheControl})
			case "media":
				if p.media != nil && strings.HasPrefix(strings.ToLower(p.media.MimeType), "audio/") {
					content = append(content, dto.MediaContent{
						Type:         dto.ContentTypeInputAudio,
						InputAudio:   &dto.MessageInputAudio{Data: p.media.Data, Format: audioFormatFromMime(p.media.MimeType)},
						CacheControl: p.cacheControl,
					})
					continue
				}
				b, reason := geminichat.MediaContent(p.media, p.file)
				if reason != "" {
					convdiag.Add(ctx, types.ConversionDiagnostic{Code: "unsupported_media_type", Severity: types.ConversionDiagnosticError, Message: reason})
					continue
				}
				b.CacheControl = p.cacheControl
				content = append(content, b)
			case "rich":
				x, err := oairesponses.ChatContent(ctx, p.args)
				if err != nil {
					return nil, err
				}
				m.Content = x
			case "call":
				call := dto.ToolCallRequest{ID: p.id, Type: "function", Function: dto.FunctionRequest{Name: p.name, Arguments: string(raw(p.args))}}
				if p.custom != "" {
					call.Type = dto.CustomType
					call.Custom = raw(map[string]string{"name": p.name, "input": p.custom})
				}
				calls = append(calls, call)
			case "result":
				value := p.args
				var more []any
				if len(p.resultMedia) > 0 {
					for _, mp := range p.resultMedia {
						if mp.media != nil && strings.HasPrefix(strings.ToLower(mp.media.MimeType), "audio/") {
							more = append(more, dto.MediaContent{Type: dto.ContentTypeInputAudio, InputAudio: &dto.MessageInputAudio{Data: mp.media.Data, Format: audioFormatFromMime(mp.media.MimeType)}})
							continue
						}
						if mc, reason := geminichat.MediaContent(mp.media, mp.file); reason == "" {
							more = append(more, mc)
						}
					}
				}
				if _, ok := r.source.(*dto.OpenAIResponsesRequest); ok {
					var err error
					value, more, err = oairesponses.ToolOutput(ctx, p.args)
					if err != nil {
						return nil, err
					}
				} else if _, claude := r.source.(*dto.ClaudeRequest); claude && kitutil.GetJsonType(raw(value)) == "array" {
					var blocks []dto.ClaudeMediaMessage
					if err := kitutil.Unmarshal(raw(value), &blocks); err != nil {
						return nil, err
					}
					text, media := claudemessages.ChatToolOutput(blocks)
					value = text
					for _, m := range media {
						more = append(more, m)
					}
				} else if _, ok := value.(string); !ok {
					value = string(raw(value))
				}
				v.Messages = append(v.Messages, dto.Message{Role: "tool", ToolCallId: p.id, Name: &p.name, Content: value})
				if len(more) > 0 {
					v.Messages = append(v.Messages, dto.Message{Role: "user", Content: more})
				}
			}
		}
		if len(content) == 1 && content[0].Type == "text" && len(content[0].CacheControl) == 0 {
			m.Content = content[0].Text
		} else if len(content) > 0 {
			m.SetMediaContent(content)
		}
		if len(calls) > 0 {
			m.SetToolCalls(calls)
		}
		if m.Content != nil || m.Refusal != nil || len(calls) > 0 {
			v.Messages = append(v.Messages, m)
		}
	}
	return v, nil
}

func (r request) applyOptions(ctx context.Context, info convmeta.Meta, out any) error {
	switch v := out.(type) {
	case *dto.OpenAIResponsesRequest:
		switch src := r.source.(type) {
		case *dto.GeneralOpenAIRequest:
			if src.N != nil && *src.N > 1 {
				return errors.New("n>1 is not supported in responses compatibility mode")
			}
			v.Text = oaichat.ResponsesFormat(src.ResponseFormat)
			v.User, v.Store, v.Metadata = src.User, src.Store, src.Metadata
			v.EnableThinking, v.ThinkingBudget = src.EnableThinking, src.ThinkingBudget
			if src.FrequencyPenalty != nil {
				v.FrequencyPenalty = raw(src.FrequencyPenalty)
			}
			if src.PresencePenalty != nil {
				v.PresencePenalty = raw(src.PresencePenalty)
			}
			if src.PromptCacheKey != "" {
				v.PromptCacheKey = raw(src.PromptCacheKey)
			}
		case *dto.ClaudeRequest:
			v.Metadata, v.ServiceTier = src.Metadata, src.ServiceTier
			if info != nil && !convmeta.OptionsOf(info).OpenRouterDialect && strings.HasSuffix(info.GetOriginModelName(), "-thinking") && !strings.HasSuffix(v.Model, "-thinking") {
				v.Model += "-thinking"
			}
		}
	case *dto.GeminiChatRequest:
		opts := convmeta.OptionsOf(info)
		model := convmeta.UpstreamModelName(info)
		if model == "" {
			model = r.model
		}
		if opts.Gemini.SupportsImagineModel(model) {
			v.GenerationConfig.ResponseModalities = []string{"TEXT", "IMAGE"}
		}
		for _, category := range gemini.SafetySettingCategories {
			if threshold := opts.Gemini.SafetySettingFor(category); threshold != "" {
				v.SafetySettings = append(v.SafetySettings, dto.GeminiChatSafetySettings{Category: category, Threshold: threshold})
			}
		}
		switch src := r.source.(type) {
		case *dto.GeneralOpenAIRequest:
			g := &v.GenerationConfig
			if src.Seed != nil {
				seed := int64(*src.Seed)
				g.Seed = &seed
			}
			g.ImageConfig = src.ImageConfig
			if err := googleOptions(src, v); err != nil {
				return err
			}
			if src.ResponseFormat != nil {
				switch src.ResponseFormat.Type {
				case "json_object":
					g.ResponseMimeType = "application/json"
				case "json_schema":
					g.ResponseMimeType = "application/json"
					gemini.ApplyResponseSchema(ctx, g, src.ResponseFormat.JsonSchema, "response_format.json_schema", opts.Gemini.SupportsJSONSchemaModel(model))
				case "":
					if len(src.ResponseFormat.JsonSchema) > 0 {
						g.ResponseMimeType = "application/json"
						gemini.ApplyResponseSchema(ctx, g, src.ResponseFormat.JsonSchema, "response_format.json_schema", opts.Gemini.SupportsJSONSchemaModel(model))
					}
				}
			}
			return gemini.ApplyThinkingConfig(ctx, v, info, *src)
		case *dto.OpenAIResponsesRequest:
			return oairesponses.GeminiFormat(ctx, src.Text, v, opts.Gemini.SupportsJSONSchemaModel(model))
		}
	}
	return nil
}
