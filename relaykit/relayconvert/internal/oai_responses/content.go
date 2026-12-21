package oairesponses

import (
	"context"
	"github.com/QuantumNous/new-api/relaykit/dto"
)

func ChatContent(ctx context.Context, v any) (any, error) {
	return responsesInputContentToChatContent(ctx, v)
}
func ClaudeContent(ctx context.Context, v any) ([]dto.ClaudeMediaMessage, error) {
	return responsesInputContentToClaudeMediaMessages(ctx, v)
}
func GeminiContent(ctx context.Context, v any) ([]dto.GeminiPart, error) {
	return responsesInputContentToGeminiParts(ctx, v)
}
func GeminiFormat(ctx context.Context, v []byte, r *dto.GeminiChatRequest, schema bool) error {
	return applyResponsesTextToGemini(ctx, v, r, schema)
}
func ToolOutput(ctx context.Context, v any) (any, []any) { return responsesToolOutputToChat(ctx, v) }
func ClaudeResult(ctx context.Context, v any) any        { return responsesToolOutputToClaude(ctx, v) }
func GeminiResult(ctx context.Context, item map[string]any, names map[string]string, media bool) (dto.GeminiPart, []dto.GeminiPart, error) {
	return responsesFunctionOutputItemToGeminiPart(ctx, item, names, media)
}
