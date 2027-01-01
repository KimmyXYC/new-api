package translation

import (
	"errors"
	"fmt"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/claude_messages"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/gemini_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_responses"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
	"strings"
)

// Each event addresses one candidate and, for tools, one block in that
// candidate. A finish is independent of a trailing usage-only frame.
type event struct {
	part
	choice int
}
type Stream struct {
	usageText                 strings.Builder
	completed                 map[int]bool
	histories                 map[int]turn
	ignored                   map[int]bool
	thinking                  map[int]bool
	nativeBlocks              map[int]*nativeStreamBlock
	tail                      *event
	From, To                  types.RelayFormat
	ID, Model                 string
	Created                   int64
	IncludeUsage              bool
	Writer                    *oaichat.ChatToResponsesStreamState
	partial                   *geminichat.GeminiToChatStreamState
	usage                     *dto.Usage
	claudeUsage               dto.ClaudeUsage
	started, finished, closed bool
	sequence                  *int
	active                    string
	block                     int
	nextCall                  int
	calls                     map[[2]int]*pending
	order                     [][2]int
	seen                      map[int]bool
	native                    turn
	bytes                     int
}
type pending struct {
	part
	arguments strings.Builder
}
type nativeStreamBlock struct {
	block dto.ClaudeMediaMessage
	input strings.Builder
}

func NewStream(from, to types.RelayFormat, id, model string, created int64, include, sequence bool) *Stream {
	s := &Stream{completed: map[int]bool{}, histories: map[int]turn{}, ignored: map[int]bool{}, thinking: map[int]bool{}, nativeBlocks: map[int]*nativeStreamBlock{}, From: from, To: to, ID: id, Model: model, Created: created, IncludeUsage: include, calls: make(map[[2]int]*pending), seen: make(map[int]bool)}
	if from == Gemini {
		s.partial = geminichat.NewGeminiToChatStreamState(id, created)
	}
	if to == Responses {
		if id == "" {
			s.ID = "resp_" + kitutil.GetUUID()
		}
		s.Writer = oaichat.NewChatToResponsesStreamState(s.ID, model)
		s.Writer.EmitSequenceNumber = sequence
		if created != 0 {
			s.Writer.Created = created
		}
	}
	return s
}
func (s *Stream) StreamUsage() *dto.Usage { return s.usage }
func (s *Stream) SetStreamUsage(u *dto.Usage) {
	s.usage = u
	if s.Writer != nil {
		s.Writer.SetStreamUsage(u)
	}
}
func (s *Stream) UsageText() string {
	if s.Writer != nil {
		return s.Writer.UsageText()
	}
	return s.usageText.String()
}
func (s *Stream) claudeEvents(v *dto.ClaudeResponse) ([]event, error) {
	index := 0
	if v.Index != nil {
		index = *v.Index
	}
	p := part{index: index}
	switch v.Type {
	case "message_start":
		if v.Message != nil {
			if v.Message.Usage != nil {
				s.claudeUsage = *v.Message.Usage
			}
			if v.Message.Id != "" {
				s.ID = v.Message.Id
			}
			if v.Message.Model != "" {
				s.Model = v.Message.Model
			}
		}
		p.kind = "start"
	case "content_block_start":
		if v.ContentBlock == nil {
			return nil, nil
		}
		b := v.ContentBlock
		s.ignored[index] = b.Type != "tool_use" && b.Type != "thinking" && b.Type != "text" && b.Type != "redacted_thinking"
		s.thinking[index] = b.Type == "thinking"
		switch b.Type {
		case "tool_use":
			p.kind, p.id, p.name = "call", b.Id, b.Name
			if b.Input != nil && string(raw(b.Input)) != "{}" {
				p.text = string(raw(b.Input))
			}
		case "redacted_thinking":
			p.kind, p.signature = b.Type, b.Data
		case "thinking":
			p.kind = "thinking"
			if b.Thinking != nil {
				p.text = *b.Thinking
			}
		case "text":
			p.kind, p.text = "text", b.GetText()
		default:
			if isClaudeNativeToolBlock(b.Type) {
				if b.Type == "server_tool_use" || b.Type == "mcp_tool_use" {
					s.nativeBlocks[index] = &nativeStreamBlock{block: *b}
				} else {
					p.kind, p.raw = "native_block", raw(b)
				}
			}
		}
	case "content_block_delta":
		if v.Delta == nil {
			return nil, nil
		}
		if nb := s.nativeBlocks[index]; nb != nil {
			if v.Delta.Type == "input_json_delta" && v.Delta.PartialJson != nil {
				nb.input.WriteString(*v.Delta.PartialJson)
			}
			return nil, nil
		}
		if s.ignored[index] {
			return nil, nil
		}
		d := v.Delta
		switch d.Type {
		case "text_delta":
			p.kind, p.text = "text", d.GetText()
		case "thinking_delta":
			if !s.thinking[index] && s.To == Gemini {
				return nil, nil
			}
			if d.Thinking != nil {
				p.kind, p.text = "thinking", *d.Thinking
			}
		case "signature_delta":
			p.kind, p.signature = "signature", d.Signature
		case "input_json_delta":
			if d.PartialJson != nil {
				p.kind, p.text = "call", *d.PartialJson
			}
		}
	case "content_block_stop":
		if nb := s.nativeBlocks[index]; nb != nil {
			delete(s.nativeBlocks, index)
			if nb.input.Len() > 0 {
				nb.block.Input = arguments(nb.input.String())
			}
			p.kind, p.raw = "native_block", raw(nb.block)
		}
	case "message_delta":
		if v.Usage != nil {
			u := *v.Usage
			if u.InputTokens == 0 {
				u.InputTokens = s.claudeUsage.InputTokens
			}
			if u.CacheReadInputTokens == 0 {
				u.CacheReadInputTokens = s.claudeUsage.CacheReadInputTokens
			}
			if u.CacheCreationInputTokens == 0 {
				u.CacheCreationInputTokens = s.claudeUsage.CacheCreationInputTokens
			}
			if u.CacheCreation == nil {
				u.CacheCreation = s.claudeUsage.CacheCreation
			}
			if u.ServerToolUse == nil {
				u.ServerToolUse = s.claudeUsage.ServerToolUse
			}
			s.claudeUsage = u
			s.SetStreamUsage(claudemessages.UsageFromClaudeAPIUsage(&u))
		}
		if v.Delta != nil && v.Delta.StopReason != nil {
			p.kind, p.text = "finish", claudemessages.StopReasonClaudeToOpenAI(*v.Delta.StopReason)
		}
	case "message_stop":
		if !s.finished {
			p.kind, p.text = "finish", "stop"
		}
	case "error":
		return nil, errors.New("upstream messages stream failed")
	}
	if p.kind == "" || p.kind == "text" && p.text == "" {
		return nil, nil
	}
	return []event{{part: p}}, nil
}
func (s *Stream) responseEvents(v *dto.ResponsesStreamResponse) ([]event, error) {
	if v.SequenceNumber != nil {
		if s.sequence != nil && *v.SequenceNumber <= *s.sequence {
			return nil, nil
		}
		seq := *v.SequenceNumber
		s.sequence = &seq
	}
	i := 0
	if v.OutputIndex != nil {
		i = *v.OutputIndex
	}
	p := part{index: i, text: v.Delta}
	switch v.Type {
	case "response.created":
		p.kind = "start"
	case "response.output_text.delta", "response.refusal.delta":
		p.kind = "text"
		s.seen[i] = true
	case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
		if s.To == Gemini && v.Type == "response.reasoning_summary_text.delta" {
			return nil, nil
		}
		p.kind = "thinking"
		s.seen[i] = true
	case "response.output_item.added", "response.output_item.done":
		if v.Item == nil {
			return nil, nil
		}
		b := v.Item
		if b.Type == "function_call" || b.Type == "custom_tool_call" {
			id := b.CallId
			if id == "" {
				id = b.ID
			}
			name := convmeta.NamespacedToolName(b.Namespace, b.Name)
			argsText := str(b.Arguments)
			if b.Type == "custom_tool_call" {
				if input := b.InputString(); input != "" {
					argsText = string(raw(map[string]string{"input": input}))
				}
			}
			if old := s.calls[[2]int{0, i}]; old != nil {
				if old.arguments.Len() > 0 || argsText == "" {
					return nil, nil
				}
				// id and name were already emitted when the item was added; emit only arguments.
				p.kind, p.text = "call", argsText
				s.seen[i] = true
				break
			}
			p.kind, p.id, p.name, p.text = "call", id, name, argsText
			s.seen[i] = true
		} else if b.EncryptedContent != "" && v.Type == "response.output_item.done" {
			s.seen[i] = true
			p.kind, p.id, p.signature = "encrypted", b.ID, b.EncryptedContent
		} else if v.Type == "response.output_item.done" && isResponsesNativeToolItem(b.Type) {
			s.seen[i] = true
			p.kind, p.raw = "native_block", raw(b)
		}
	case "response.function_call_arguments.delta", "response.custom_tool_call_input.delta":
		p.kind = "call"
		s.seen[i] = true
	case "response.function_call_arguments.done":
		if v.Arguments != nil {
			if c := s.calls[[2]int{0, i}]; c == nil || c.arguments.Len() == 0 {
				p.kind, p.text = "call", *v.Arguments
			}
		}
	case "response.completed", "response.done", "response.incomplete":
		var out []event
		reason := "stop"
		if v.Type == "response.incomplete" {
			reason = "length"
		}
		if v.Response != nil {
			if f, ok := oairesponses.ResponsesFinishReasonFromStatus(v.Response); ok {
				reason = f
			}
			for j, b := range v.Response.Output {
				if s.seen[j] {
					continue
				}
				var t turn
				t.responseWithNative(b, true)
				for _, q := range t.parts {
					q.index = j
					if q.kind == "call" {
						q.text = string(raw(q.args))
					}
					out = append(out, event{part: q})
				}
			}
		}
		return append(out, event{part: part{kind: "finish", text: reason}}), nil
	case "response.failed", "response.error", "error", "response.cancelled":
		return nil, errors.New("upstream responses stream failed")
	}
	if p.kind == "" {
		return nil, nil
	}
	return []event{{part: p}}, nil
}
func (s *Stream) decode(v any) ([]event, error) {
	var out []event
	switch x := v.(type) {
	case *dto.ClaudeResponse:
		return s.claudeEvents(x)
	case *dto.ResponsesStreamResponse:
		return s.responseEvents(x)
	case *dto.GeminiChatResponse:
		complete, err := s.partial.CompleteParts(x)
		if err != nil {
			return nil, err
		}
		if complete == nil {
			return nil, nil
		}
		for _, c := range complete.Candidates {
			var t turn
			t.gemini(c.Content.Parts)
			if s.To != Claude {
				t.renderInlineMedia()
			}
			i := int(c.Index)
			for _, p := range t.parts {
				if p.kind == "call" {
					p.index = s.nextCall
					s.nextCall++
					if p.args != nil {
						p.text = string(raw(p.args))
					} else {
						p.text = "{}"
					}
					if p.id == "" {
						p.id = "call_" + kitutil.GetUUID()
					}
				}
				out = append(out, event{part: p, choice: i})
			}
			if a := s.partial.Annotations(c, t.text("text")); len(a) > 0 {
				out = append(out, event{choice: i, part: part{kind: "annotations", text: string(a)}})
			}
			if c.FinishReason != nil && *c.FinishReason != "" {
				out = append(out, event{choice: i, part: part{kind: "finish", text: geminiStop(*c.FinishReason)}})
			}
		}
		if len(complete.Candidates) == 0 && complete.PromptFeedback != nil && complete.PromptFeedback.BlockReason != nil {
			out = append(out, event{part: part{kind: "finish", text: "content_filter"}})
		}
	case *dto.ChatCompletionsStreamResponse:
		if x.Id != "" {
			s.ID = x.Id
		}
		if x.Model != "" {
			s.Model = x.Model
		}
		for _, c := range x.Choices {
			d := c.Delta
			if d.Role != "" {
				out = append(out, event{choice: c.Index, part: part{kind: "start"}})
			}
			if v := d.GetReasoningContent(); v != "" {
				out = append(out, event{choice: c.Index, part: part{kind: "thinking", text: v}})
			}
			if v := d.GetContentString(); v != "" {
				out = append(out, event{choice: c.Index, part: part{kind: "text", text: v}})
			}
			if d.Refusal != nil && *d.Refusal != "" {
				out = append(out, event{choice: c.Index, part: part{kind: "text", text: *d.Refusal}})
			}
			if len(d.Annotations) > 0 {
				out = append(out, event{choice: c.Index, part: part{kind: "annotations", text: string(d.Annotations)}})
			}
			for j, call := range d.ToolCalls {
				if call.Index != nil {
					j = *call.Index
				}
				out = append(out, event{choice: c.Index, part: part{kind: "call", index: j, id: call.ID, name: call.Function.Name, text: call.Function.Arguments}})
			}
			if c.FinishReason != nil && *c.FinishReason != "" {
				out = append(out, event{choice: c.Index, part: part{kind: "finish", text: *c.FinishReason}})
			}
		}
	default:
		return nil, fmt.Errorf("unsupported stream frame %T", v)
	}
	return out, nil
}
