package geminichat

import (
	"github.com/QuantumNous/new-api/relaykit/dto"
	"strings"
)

// CompleteParts resolves Gemini JSONPath fragments before dispatching a tool call.
func (s *GeminiToChatStreamState) CompleteParts(response *dto.GeminiChatResponse) (*dto.GeminiChatResponse, error) {
	return s.preparePartialFunctionCalls(response)
}

// IncompleteToolError reports a Gemini partial function call whose stream ended
// before willContinue cleared.
func (s *GeminiToChatStreamState) IncompleteToolError() error {
	if s == nil {
		return nil
	}
	return s.incompletePartialToolError()
}

func MediaContent(inline *dto.GeminiInlineData, file *dto.GeminiFileData) (dto.MediaContent, string) {
	return geminiMediaToChatContent(inline, file)
}

// Annotations uses byte offsets in the rendered text, including media markup.
func (s *GeminiToChatStreamState) Annotations(c dto.GeminiChatCandidate, rendered string) []byte {
	parts := make([]renderedGeminiPart, len(c.Content.Parts))
	offset := 0
	for i, p := range c.Content.Parts {
		parts[i].startByte = -1
		if p.Thought || p.Text == "" {
			continue
		}
		j := strings.Index(rendered[offset:], p.Text)
		if j < 0 {
			continue
		}
		parts[i] = renderedGeminiPart{text: p.Text, startByte: offset + j}
		offset += j + len(p.Text)
	}
	if s == nil {
		return groundingAnnotationsToChat(c.GroundingMetadata, parts, rendered)
	}
	g := s.groundingByCandidate[c.Index]
	if g == nil {
		g = newGeminiGroundingStreamCandidate()
		s.groundingByCandidate[c.Index] = g
	}
	g.appendContent(c.Content, parts, rendered)
	return g.groundingAnnotations(c.GroundingMetadata, c.Index, s.sentGroundingAnnotations)
}
