package oaichat

import (
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
)

// GeminiOutput keeps native billing metadata independent of candidate rendering.
func GeminiOutput(c []dto.GeminiChatCandidate, u *dto.Usage, info convmeta.Meta) *dto.GeminiChatResponse {
	return newGeminiStreamResponse(c, u, info)
}

// OutputDelta writes a single semantic delta using the same sequence allocator
// as hosted tools and terminal errors.
func (s *ChatToResponsesStreamState) OutputDelta(kind, value string, call dto.ToolCallResponse) ([]ChatToResponsesStreamEvent, error) {
	if s.finalized {
		return nil, nil
	}
	out := s.ensureCreated()
	switch kind {
	case "text", "refusal":
		out = append(out, s.appendTextDelta(value)...)
	case "thinking":
		out = append(out, s.appendReasoningDelta(value)...)
	case "call":
		events, e := s.appendToolCallDelta(call)
		return append(out, events...), e
	case "annotations":
		events, e := s.appendAnnotationDelta([]byte(value))
		return append(out, events...), e
	case "finish":
		s.applyFinishReason(value)
		out = append(out, s.doneDeltaEvents()...)
	}
	return out, nil
}
func (s *ChatToResponsesStreamState) EncryptedReasoning(data string) []ChatToResponsesStreamEvent {
	if s.finalized {
		return nil
	}
	out := s.ensureCreated()
	item := dto.ResponsesOutput{Type: "reasoning", ID: s.ID + "_context", EncryptedContent: data, Status: "completed"}
	i := s.nextOutputIndex
	s.nextOutputIndex++
	for _, kind := range []string{"response.output_item.added", "response.output_item.done"} {
		out = append(out, s.event(kind, dto.ResponsesStreamResponse{Item: &item, OutputIndex: &i, ItemID: item.ID}))
	}
	return out
}

func ResponseCall(id, name, args, status string, tools *convmeta.ResponsesToolState) (dto.ResponsesOutput, error) {
	return chatToolCallToResponsesOutput(dto.ToolCallRequest{Type: "function", ID: id, Function: dto.FunctionRequest{Name: name, Arguments: args}}, "", 0, status, tools)
}
func ResponseAnnotations(v []byte) ([]any, error) { return chatAnnotationsToResponses(v) }

func ResponsesFormat(f *dto.ResponseFormat) []byte {
	return convertChatResponseFormatToResponsesText(f)
}
