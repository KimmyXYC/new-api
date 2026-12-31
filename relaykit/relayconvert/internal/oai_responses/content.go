package oairesponses

import (
	"context"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
)

func ChatContent(ctx context.Context, v any) (any, error) {
	return new(responsesChatHistory).convertContent(ctx, 0, v)
}
func ClaudeContent(ctx context.Context, v any, role string) ([]dto.ClaudeMediaMessage, error) {
	return responsesInputContentToClaudeMediaMessages(ctx, v, role, &claude.MessageCache{})
}
func GeminiContent(ctx context.Context, v any) ([]dto.GeminiPart, error) {
	return responsesInputContentToGeminiParts(ctx, v)
}
func GeminiFormat(ctx context.Context, v []byte, r *dto.GeminiChatRequest, schema bool) error {
	return applyResponsesTextToGemini(ctx, v, r, schema)
}
func ToolOutput(ctx context.Context, v any) (any, []any, error) {
	return new(responsesChatHistory).convertToolOutput(ctx, 0, v)
}
func ClaudeResult(ctx context.Context, id string, v any) (any, error) {
	result, err := responsesToolOutputToClaude(ctx, id, v, &claude.MessageCache{})
	return result.Content, err
}
func GeminiResult(ctx context.Context, item map[string]any, names map[string]string, media bool) (dto.GeminiPart, []dto.GeminiPart, error) {
	return responsesFunctionOutputItemToGeminiPart(ctx, item, names, media)
}
