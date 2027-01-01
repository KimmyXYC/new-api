package translation

import (
	"fmt"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/claude_messages"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/gemini_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
	"strings"
)

type candidate struct {
	turn
	annotations []byte
	index       int
	finish      string
}
type response struct {
	created   int64
	id, model string
	choices   []candidate
	usage     *dto.Usage
}

func geminiStop(s string) string {
	switch s {
	case "MAX_TOKENS", "CONTINUATION":
		return "length"
	case "STOP", "":
		return "stop"
	default:
		return "content_filter"
	}
}
func readResponse(info convmeta.Meta, in any, u *dto.Usage) response {
	r := response{model: convmeta.UpstreamModelName(info), usage: u}
	for i, t := range nativeTurns(in) {
		c := candidate{turn: t, index: i, finish: "stop"}
		switch v := in.(type) {
		case *dto.ClaudeResponse:
			r.id, r.model = v.Id, v.Model
			c.finish = claudemessages.StopReasonClaudeToOpenAI(v.StopReason)
		case *dto.GeminiChatResponse:
			c.index = int(v.Candidates[i].Index)
			if f := v.Candidates[i].FinishReason; f != nil {
				c.finish = geminiStop(*f)
			}
		case *dto.OpenAIResponsesResponse:
			r.id, r.model = v.ID, v.Model
			r.created = int64(v.CreatedAt)
			if f, ok := oairesponses.ResponsesFinishReasonFromStatus(v); ok {
				c.finish = f
			}
		case *dto.OpenAITextResponse:
			r.id, r.model = v.Id, v.Model
			_ = kitutil.Unmarshal(raw(v.Created), &r.created)
			c.annotations = v.Choices[i].Message.Annotations
			c.finish = v.Choices[i].FinishReason
			c.index = v.Choices[i].Index
		}
		for j, p := range c.parts {
			if p.kind == "call" {
				if p.id == "" {
					c.parts[j].id = "call_" + kitutil.GetUUID()
				}
				if c.finish == "stop" || c.finish == "" {
					c.finish = "tool_calls"
				}
			}
		}
		r.choices = append(r.choices, c)
	}
	if r.id == "" {
		r.id = "chatcmpl-" + kitutil.GetUUID()
	}
	return r
}
func (c candidate) asCandidate() dto.GeminiChatCandidate {
	out := dto.GeminiChatCandidate{Index: int64(c.index), SafetyRatings: []dto.GeminiChatSafetyRating{}, Content: dto.GeminiChatContent{Role: "model", Parts: []dto.GeminiPart{}}}
	if c.finish != "" {
		reason := "STOP"
		switch c.finish {
		case "length":
			reason = "MAX_TOKENS"
		case "content_filter":
			reason = "SAFETY"
		}
		out.FinishReason = &reason
	}
	for _, p := range c.parts {
		b := dto.GeminiPart{}
		switch p.kind {
		case "text", "thinking":
			b.Thought = p.kind == "thinking"
			b.Text = p.text
		case "refusal":
			b.Text = p.text
		case "call":
			b.FunctionCall = &dto.FunctionCall{ID: p.id, FunctionName: p.name, Arguments: p.args}
		case "media":
			b.InlineData, b.FileData = p.media, p.file
		default:
			continue
		}
		out.Content.Parts = append(out.Content.Parts, b)
	}
	return out
}
func claudeStop(f string) string {
	switch f {
	case "length":
		return "max_tokens"
	case "tool_calls":
		return "tool_use"
	case "content_filter":
		return "refusal"
	}
	return "end_turn"
}
func (r response) render(info convmeta.Meta, to types.RelayFormat) (any, *dto.Usage, error) {
	var first candidate
	if len(r.choices) > 0 {
		first = r.choices[0]
	}
	switch to {
	case Chat:
		out := &dto.OpenAITextResponse{Id: r.id, Model: r.model, Created: r.created, Object: "chat.completion"}
		if r.usage != nil {
			out.Usage = *r.usage
		}
		for _, c := range r.choices {
			m := dto.Message{Role: "assistant", Content: c.text("text"), Annotations: c.annotations}
			if reasoning := c.text("thinking"); reasoning != "" {
				m.ReasoningContent = &reasoning
			}
			if refusal := c.text("refusal"); refusal != "" {
				m.Refusal = &refusal
			}
			var calls []dto.ToolCallResponse
			for _, p := range c.parts {
				if p.kind != "call" || p.name == "" {
					continue
				}
				call := dto.ToolCallResponse{Type: "function", ID: p.id, Function: dto.FunctionResponse{Name: p.name, Arguments: string(raw(p.args))}}
				if p.custom != "" {
					call.Type = dto.CustomType
					call.Function = dto.FunctionResponse{}
					call.Custom = &dto.CustomToolCallResponse{Name: p.name, Input: p.custom}
				}
				calls = append(calls, call)
			}
			if len(calls) > 0 {
				m.SetToolCalls(calls)
			}
			out.Choices = append(out.Choices, dto.OpenAITextResponseChoice{Index: c.index, Message: m, FinishReason: c.finish})
		}
		return out, r.usage, nil
	case Gemini:
		var cs []dto.GeminiChatCandidate
		for _, c := range r.choices {
			cs = append(cs, c.asCandidate())
		}
		return oaichat.GeminiOutput(cs, r.usage, info), r.usage, nil
	case Claude:
		out := &dto.ClaudeResponse{Id: r.id, Type: "message", Model: r.model, Role: "assistant", StopReason: claudeStop(first.finish), Usage: claude.UsageFromOpenAI(r.usage)}
		for _, p := range first.parts {
			if p.kind == "encrypted" || p.kind == "redacted_thinking" || p.kind == "native_block" {
				continue
			}
			if p.kind == "call" {
				if _, ok := p.args.(map[string]any); !ok {
					p.args = map[string]any{}
				}
			}
			p.signature = ""
			blocks := turn{parts: []part{p}}.asClaude(true)
			if len(blocks) > 0 && len(p.annotations) > 0 {
				if a := oairesponses.ClaudeAnnotations(p.annotations, p.text); len(a) > 0 {
					blocks[0].Citations = raw(a)
				}
			}
			out.Content = append(out.Content, blocks...)
		}
		return out, r.usage, nil
	case Responses:
		u := r.usage
		if u != nil && u.InputTokensDetails == nil && u.OutputTokens == 0 {
			u = oaichat.UsageFromChatUsage(u)
		}
		status, details := oaichat.ResponsesStatusFromChatFinishReason(first.finish)
		if status == "" {
			status = "completed"
		}
		out := &dto.OpenAIResponsesResponse{ID: r.id, Object: "response", CreatedAt: dto.IntValue(r.created), Model: r.model, Output: []dto.ResponsesOutput{}, Status: raw(status), IncompleteDetails: details, Usage: u}
		var texts, thoughts int
		for _, p := range first.parts {
			item := dto.ResponsesOutput{Status: status}
			switch p.kind {
			case "text":
				item.Type, item.Role, item.ID = "message", "assistant", fmt.Sprintf("%s_msg_%d", r.id, texts)
				texts++
				ann, err := oaichat.ResponseAnnotations(first.annotations)
				if err != nil {
					return nil, nil, err
				}
				item.Content = []dto.ResponsesOutputContent{{Type: "output_text", Text: p.text, Annotations: ann}}
			case "refusal":
				item.Type, item.Role, item.ID = "message", "assistant", fmt.Sprintf("%s_msg_%d", r.id, texts)
				texts++
				item.Content = []dto.ResponsesOutputContent{{Type: "refusal", Refusal: p.text}}
			case "thinking":
				item.Type, item.ID = "reasoning", fmt.Sprintf("%s_reasoning_%d", r.id, thoughts)
				thoughts++
				item.Summary = []dto.ResponsesReasoningSummaryPart{{Type: "summary_text", Text: p.text}}
			case "call":
				if strings.TrimSpace(p.name) == "" {
					continue
				}
				var err error
				item, err = oaichat.ResponseCall(p.id, p.name, string(raw(p.args)), status, convmeta.ResponsesToolStateOf(info))
				if err != nil {
					return nil, nil, err
				}
			default:
				continue
			}
			out.Output = append(out.Output, item)
		}
		return out, u, nil
	}
	return nil, nil, fmt.Errorf("unsupported response target %s", to)
}
func Response(info convmeta.Meta, target types.RelayFormat, v any, u *dto.Usage) (any, *dto.Usage, error) {
	if failure := protocolError(v, target); failure != nil {
		return failure, u, nil
	}
	r := readResponse(info, v, u)
	if g, ok := v.(*dto.GeminiChatResponse); ok && target != Claude {
		for i := range r.choices {
			c := &r.choices[i]
			c.renderInlineMedia()
			c.annotations = (*geminichat.GeminiToChatStreamState)(nil).Annotations(g.Candidates[i], c.text("text"))
		}
	}
	if x, ok := v.(*dto.OpenAITextResponse); ok && target != Responses {
		snapshot := x.Usage
		if u != nil {
			snapshot.BillingUsage = u.BillingUsage
		}
		r.usage = &snapshot
		out, _, err := r.render(info, target)
		return out, u, err
	}
	if x, ok := v.(*dto.OpenAIResponsesResponse); ok && target == Chat {
		a, err := oairesponses.ChatAnnotations(x)
		if err != nil {
			return nil, nil, err
		}
		if len(r.choices) > 0 {
			r.choices[0].annotations = a
			// Responses may carry both a summary and raw reasoning. Keep the
			// designated reasoning text and message boundaries exactly once.
			c := &r.choices[0]
			kept := c.parts[:0]
			for _, p := range c.parts {
				if p.kind != "text" && p.kind != "thinking" {
					kept = append(kept, p)
				}
			}
			c.parts = kept
			c.add(part{kind: "text", text: oairesponses.ExtractAssistantTextFromResponses(x)})
			if reasoning := oairesponses.ExtractReasoningTextFromResponses(x); reasoning != "" {
				c.add(part{kind: "thinking", text: reasoning})
			}
		}
	}
	return r.render(info, target)
}
