package oairesponses

import (
	"encoding/json"
	"github.com/QuantumNous/new-api/relaykit/dto"
)

func ChatAnnotations(v *dto.OpenAIResponsesResponse) ([]byte, error) {
	return responsesAnnotationsToChat(v)
}
func ClaudeAnnotations(a []any, text string) []json.RawMessage {
	return responsesAnnotationsToClaude(a, text)
}
