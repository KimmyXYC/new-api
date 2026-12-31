package claudemessages

import (
	"context"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oaicache"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
)

func Intent(ctx context.Context, v *dto.ClaudeRequest, info convmeta.Meta) (reasoning.Intent, reasoning.Effort, error) {
	return claudeRequestReasoningIntent(ctx, v, info)
}
func ToolOutput(value any) (any, error) {
	return claudeToolResultToResponsesOutput(value, noBreakpoints, &oaicache.Prefix{})
}
func ChatToolOutput(blocks []dto.ClaudeMediaMessage) (string, []dto.MediaContent) {
	return claudeToolResultToChat(blocks)
}
