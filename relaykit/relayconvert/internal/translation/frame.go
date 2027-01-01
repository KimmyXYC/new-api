package translation

import (
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
)

// Frame folds the deltas of one input frame into the single return value
// required by the original stateless API. It cannot join separate frames.
func Frame(info convmeta.Meta, from, to types.RelayFormat, in any, u *dto.Usage) (any, bool, error) {
	s := NewStream(from, to, "chatcmpl-"+kitutil.GetUUID(), convmeta.UpstreamModelName(info), kitutil.GetTimestamp(), false, false)
	events, err := s.decode(in)
	if err != nil {
		return nil, false, err
	}
	choices := map[int]int{}
	var cs []candidate
	stop := false
	for _, e := range events {
		i, ok := choices[e.choice]
		if !ok {
			i = len(cs)
			choices[e.choice] = i
			cs = append(cs, candidate{index: e.choice})
		}
		if e.kind == "finish" {
			stop = true
			cs[i].finish = e.text
			continue
		}
		if e.kind == "call" {
			e.args = arguments(e.text)
		}
		cs[i].add(e.part)
	}
	if to == Gemini {
		var out []dto.GeminiChatCandidate
		for _, c := range cs {
			candidate := c.asCandidate()
			if len(candidate.Content.Parts) > 0 || candidate.FinishReason != nil {
				out = append(out, candidate)
			}
		}
		if len(out) == 0 && u == nil {
			return nil, false, nil
		}
		return oaichat.GeminiOutput(out, u, info), stop, nil
	}
	out := &dto.ChatCompletionsStreamResponse{Id: s.ID, Created: s.Created, Model: s.Model, Object: "chat.completion.chunk", Usage: u}
	for _, c := range cs {
		choice := dto.ChatCompletionsStreamResponseChoice{Index: c.index}
		d := &choice.Delta
		if c.finish != "" && (from != Gemini || c.finish != "stop") {
			choice.FinishReason = &c.finish
		}
		if text := c.text("text"); text != "" {
			d.Content = &text
		}
		if text := c.text("thinking"); text != "" {
			d.ReasoningContent = &text
		}
		for _, p := range c.parts {
			switch p.kind {
			case "start":
				d.Role = "assistant"
			case "annotations":
				d.Annotations = []byte(p.text)
			case "call":
				d.ToolCalls = append(d.ToolCalls, dto.ToolCallResponse{Type: "function", Index: &p.index, ID: p.id, Function: dto.FunctionResponse{Name: p.name, Arguments: p.text}})
			}
		}
		out.Choices = append(out.Choices, choice)
	}
	return out, stop, nil
}
