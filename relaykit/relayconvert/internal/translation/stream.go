package translation

import (
	"errors"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/oai_chat"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/shared/claude"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"strings"
)

// Only retain a bounded copy for signatures. Ordinary text is forwarded as
// soon as it arrives. Tools on protocols requiring complete JSON are buffered
// separately by candidate and output index.
func (s *Stream) remember(p part) {
	s.bytes += len(p.text) + len(p.signature) + len(p.id) + len(p.name) + len(p.raw)
	if s.bytes > maxToken || len(s.native.parts) >= 256 {
		s.native.parts = nil
		s.bytes = maxToken + 1
		return
	}
	n := len(s.native.parts)
	if p.kind == "signature" {
		if n > 0 {
			s.native.parts[n-1].signature += p.signature
		}
		return
	}
	if p.kind == "text" || p.kind == "thinking" || p.kind == "refusal" {
		if n > 0 && s.native.parts[n-1].kind == p.kind && s.native.parts[n-1].index == p.index && s.native.parts[n-1].signature == "" {
			s.native.parts[n-1].text += p.text
			s.native.parts[n-1].signature = p.signature
			return
		}
	} else if p.kind != "redacted_thinking" && p.kind != "encrypted" && p.kind != "call" && p.kind != "native_block" {
		return
	}
	s.native.add(p)
}
func (s *Stream) token(info convmeta.Meta) string {
	if s.bytes > maxToken {
		return ""
	}
	visible := turn{}
	for _, p := range s.native.parts {
		if p.kind == "encrypted" || p.kind == "redacted_thinking" || p.kind == "native_block" {
			continue
		}
		if p.kind == "call" {
			p.args = arguments(p.text)
			p.text = ""
		}
		if p.kind == "refusal" && s.To != Chat {
			p.kind = "text"
		}
		visible.add(p)
	}
	return seal(info, s.From, s.native, visible)
}
func (s *Stream) closeBlock() []any {
	if s.active == "" {
		return nil
	}
	i := s.block
	s.block++
	s.active = ""
	return []any{&dto.ClaudeResponse{Type: "content_block_stop", Index: &i}}
}
func (s *Stream) writeClaude(info convmeta.Meta, e event) []any {
	var out []any
	if !s.started {
		s.started = true
		model := convmeta.UpstreamModelName(info)
		if model == "" || s.From == Chat {
			model = s.Model
		}
		startUsage := &dto.ClaudeUsage{}
		if s.usage != nil {
			startUsage = claude.UsageFromOpenAI(s.usage)
		}
		out = append(out, &dto.ClaudeResponse{Type: "message_start", Message: &dto.ClaudeMediaMessage{Type: "message", Id: s.ID, Model: model, Role: "assistant", Content: []any{}, Usage: startUsage}})
	}
	switch e.kind {
	case "media":
		out = append(out, s.closeBlock()...)
		for _, b := range (turn{parts: []part{e.part}}).asClaude(false) {
			i := s.block
			s.active = b.Type
			out = append(out, &dto.ClaudeResponse{Type: "content_block_start", Index: &i, ContentBlock: &b})
			out = append(out, s.closeBlock()...)
		}
	case "text", "thinking", "refusal":
		blockKind := e.kind
		if blockKind == "refusal" {
			blockKind = "text"
		}
		if blockKind != s.active {
			out = append(out, s.closeBlock()...)
			s.active = blockKind
			b := &dto.ClaudeMediaMessage{Type: blockKind}
			if blockKind == "thinking" {
				b.Thinking = new(string)
			} else {
				b.Text = new(string)
			}
			i := s.block
			out = append(out, &dto.ClaudeResponse{Type: "content_block_start", Index: &i, ContentBlock: b})
		}
		d := &dto.ClaudeMediaMessage{Type: blockKind + "_delta"}
		if blockKind == "thinking" {
			d.Thinking = &e.text
		} else {
			d.Text = &e.text
		}
		i := s.block
		out = append(out, &dto.ClaudeResponse{Type: "content_block_delta", Index: &i, Delta: d})
	case "call":
		out = append(out, s.closeBlock()...)
		i := s.block
		s.active = "tool_use"
		out = append(out, &dto.ClaudeResponse{Type: "content_block_start", Index: &i, ContentBlock: &dto.ClaudeMediaMessage{Type: "tool_use", Name: e.name, Id: e.id, Input: map[string]any{}}}, &dto.ClaudeResponse{Type: "content_block_delta", Index: &i, Delta: &dto.ClaudeMediaMessage{Type: "input_json_delta", PartialJson: &e.text}})
		out = append(out, s.closeBlock()...)
	case "finish":
		out = append(out, s.closeBlock()...)
		if token := s.token(info); token != "" {
			i := s.block
			s.active = "redacted_thinking"
			out = append(out, &dto.ClaudeResponse{Type: "content_block_start", Index: &i, ContentBlock: &dto.ClaudeMediaMessage{Type: "redacted_thinking", Data: token}})
			out = append(out, s.closeBlock()...)
		}
		if info != nil {
			if m := info.EnsureClaudeConvertInfo(); m != nil {
				m.Done = true
			}
		}
		stop := claudeStop(e.text)
		if len(s.calls) > 0 && stop == "end_turn" {
			stop = "tool_use"
		}
		out = append(out, &dto.ClaudeResponse{Type: "message_delta", Delta: &dto.ClaudeMediaMessage{StopReason: &stop}, Usage: claude.UsageFromOpenAI(s.usage)}, &dto.ClaudeResponse{Type: "message_stop"})
	}
	return out
}
func (s *Stream) write(info convmeta.Meta, e event) ([]any, error) {
	if e.kind == "native_block" {
		return nil, nil
	}
	var out []any
	switch s.To {
	case Responses:
		s.Writer.Tools = convmeta.ResponsesToolStateOf(info)
		call := dto.ToolCallResponse{Index: &e.index, ID: e.id, Type: "function", Function: dto.FunctionResponse{Name: e.name, Arguments: e.text}}
		events, err := s.Writer.OutputDelta(e.kind, e.text, call)
		if err != nil {
			return nil, err
		}
		for _, v := range events {
			out = append(out, v)
		}
	case Claude:
		if s.From == Chat && e.kind == "start" {
			return nil, nil
		}
		return s.writeClaude(info, e), nil
	case Gemini:
		c := candidate{index: e.choice}
		switch e.kind {
		case "text", "thinking", "call", "media", "refusal":
			p := e.part
			if p.kind == "refusal" {
				p.kind = "text"
			}
			c.add(p)
		case "finish":
			c.finish = e.text
		default:
			return nil, nil
		}
		b := c.asCandidate()
		if e.kind == "finish" {
			if token := s.token(info); token != "" {
				b.Content.Parts = append(b.Content.Parts, dto.GeminiPart{ThoughtSignature: raw(token)})
			}
		}
		usage := s.usage
		if s.From == Claude && e.kind == "call" {
			usage = nil
		}
		chunk := oaichat.GeminiOutput([]dto.GeminiChatCandidate{b}, usage, info)
		if s.From == Responses {
			chunk.UsageMetadata.BillingUsage = nil
			if chunk.UsageMetadata.PromptTokenCount == 0 && info != nil {
				chunk.UsageMetadata.PromptTokenCount = info.GetEstimatePromptTokens()
				chunk.UsageMetadata.TotalTokenCount += chunk.UsageMetadata.PromptTokenCount
			}
		}
		out = append(out, chunk)
	case Chat:
		d := dto.ChatCompletionsStreamResponseChoiceDelta{}
		var finish *string
		switch e.kind {
		case "start":
			if s.started {
				return nil, nil
			}
			s.started = true
			d.Role = "assistant"
		case "text":
			d.Content = &e.text
		case "refusal":
			d.Refusal = &e.text
		case "annotations":
			d.Annotations = []byte(e.text)
		case "thinking":
			d.ReasoningContent = &e.text
		case "call":
			d.ToolCalls = []dto.ToolCallResponse{{Type: "function", ID: e.id, Index: &e.index, Function: dto.FunctionResponse{Name: e.name, Arguments: e.text}}}
		case "finish":
			if s.hasCall(e.choice) && e.text == "stop" {
				e.text = "tool_calls"
			}
			finish = &e.text
			if token := s.token(info); token != "" {
				d.ReasoningDetails = details(token)
			}
		default:
			return nil, nil
		}
		chunk := dto.ChatCompletionsStreamResponse{Id: s.ID, Model: s.Model, Object: "chat.completion.chunk", Created: s.Created, Choices: []dto.ChatCompletionsStreamResponseChoice{{Delta: d, Index: e.choice, FinishReason: finish}}}
		if finish != nil && s.From != Responses {
			chunk.Usage = s.usage
		}
		if s.From == Responses {
			out = append(out, chunk)
		} else {
			out = append(out, &chunk)
		}
	}
	return out, nil
}
func (s *Stream) Chunk(info convmeta.Meta, v any, u *dto.Usage) ([]any, *dto.Usage, error) {
	if s.closed {
		return nil, s.usage, nil
	}
	if v, ok := v.(*dto.ResponsesStreamResponse); ok {
		if v.IsFailure() {
			s.closed = true
			if u != nil {
				s.SetStreamUsage(u)
			}
			return nil, s.usage, errors.New("upstream responses stream failed")
		}
		if s.To == Gemini && v.Type != "response.completed" && v.Type != "response.done" && v.Type != "response.incomplete" {
			u = &dto.Usage{}
		}
	}
	if s.finished && s.From == Claude && s.To == Gemini && u != nil && s.usage != nil {
		if u.CompletionTokens == s.usage.CompletionTokens && (u.PromptTokens == 0 || u.PromptTokens == s.usage.PromptTokens) {
			return nil, s.usage, nil
		}
		u = dto.MergeUsageNonZero(dto.MergeUsageNonZero(nil, s.usage), u)
	}
	if u != nil {
		s.SetStreamUsage(u)
	}
	if s.tail != nil && u != nil {
		e := *s.tail
		s.tail = nil
		s.native = s.histories[e.choice]
		return s.writeClaude(info, e), s.usage, nil
	}
	if s.finished && s.From != Gemini && s.From != Chat {
		if s.To == Gemini && u != nil {
			return []any{oaichat.GeminiOutput(nil, s.usage, info)}, s.usage, nil
		}
		return nil, s.usage, nil
	}
	if s.From == Gemini && convmeta.UpstreamModelName(info) != "" {
		s.Model = convmeta.UpstreamModelName(info)
	}
	events, err := s.decode(v)
	if err != nil {
		s.closed = true
		return nil, s.usage, err
	}
	var out []any
	if s.From == Gemini && s.To == Chat && !s.started && len(events) > 0 {
		out, err = s.write(info, event{part: part{kind: "start"}})
		if err != nil {
			return nil, s.usage, err
		}
	}
	if len(events) == 0 && s.finished && s.To == Gemini && u != nil {
		return []any{oaichat.GeminiOutput(nil, s.usage, info)}, s.usage, nil
	}
	for _, e := range events {
		if s.completed[e.choice] {
			continue
		}
		s.native = s.histories[e.choice]
		if s.From == Responses {
			switch e.kind {
			case "text", "thinking", "refusal":
				s.usageText.WriteString(e.text)
			case "call":
				if s.calls[[2]int{e.choice, e.index}] == nil {
					s.usageText.WriteString(e.name)
				}
				s.usageText.WriteString(e.text)
			}
		}
		if e.choice != 0 && (s.To == Claude || s.To == Responses) {
			continue
		}
		if e.kind == "call" {
			key := [2]int{e.choice, e.index}
			c := s.calls[key]
			if c == nil {
				c = &pending{part: e.part}
				s.calls[key] = c
				s.order = append(s.order, key)
			}
			if e.name != "" {
				c.name = e.name
			}
			if e.id != "" {
				c.id = e.id
			}
			c.arguments.WriteString(e.text)
			if s.To == Gemini || s.To == Claude {
				continue
			}
		} else if convmeta.OptionsOf(info).TurnKey != nil {
			s.remember(e.part)
			s.histories[e.choice] = s.native
		}
		if e.kind == "finish" {
			if s.From == Claude && e.text == "length" {
				s.order = nil
			}
			frames, err := s.flushCalls(info, e.choice)
			if err != nil {
				return nil, s.usage, err
			}
			out = append(out, frames...)
			s.finished = true
			s.completed[e.choice] = true
			s.histories[e.choice] = s.native
			if s.To == Claude && (s.usage == nil || s.From == Chat && u == nil) {
				s.tail = &e
				continue
			}
		}
		frames, err := s.write(info, e)
		if err != nil {
			return nil, s.usage, err
		}
		out = append(out, frames...)
	}
	return out, s.usage, nil
}
func (s *Stream) flushCalls(info convmeta.Meta, choice int) ([]any, error) {
	var out []any
	for _, key := range s.order {
		if key[0] != choice {
			continue
		}
		c := s.calls[key]
		p := c.part
		p.text = c.arguments.String()
		if p.text == "" {
			p.text = "{}"
		}
		if convmeta.OptionsOf(info).TurnKey != nil {
			s.remember(p)
		}
		if s.To != Gemini && s.To != Claude {
			continue
		}
		if strings.TrimSpace(p.name) == "" {
			return nil, errors.New("missing function name")
		}
		var args map[string]any
		if kitutil.UnmarshalJsonStr(p.text, &args) != nil || args == nil {
			return nil, errors.New("invalid tool arguments")
		}
		p.args = args
		frames, err := s.write(info, event{part: p, choice: choice})
		if err != nil {
			return nil, err
		}
		out = append(out, frames...)
	}
	return out, nil
}
func (s *Stream) Finalize(info convmeta.Meta) ([]any, *dto.Usage, error) {
	if s.closed {
		return nil, s.usage, nil
	}
	s.closed = true
	if s.From == Gemini && s.partial != nil {
		if err := s.partial.IncompleteToolError(); err != nil {
			return nil, s.usage, err
		}
	}
	s.native = s.histories[0]
	if s.tail != nil {
		return s.writeClaude(info, *s.tail), s.usage, nil
	}
	var out []any
	if !s.finished && s.To == Claude && (s.started || len(s.order) > 0) {
		if info != nil {
			if meta := info.EnsureClaudeConvertInfo(); meta != nil && meta.Usage != nil {
				s.usage = meta.Usage
			}
		}
		frames, err := s.flushCalls(info, 0)
		if err != nil {
			return nil, s.usage, err
		}
		out = append(out, frames...)
		out = append(out, s.writeClaude(info, event{part: part{kind: "finish", text: "stop"}})...)
		return out, s.usage, nil
	}
	if !s.finished && s.From != Claude && s.To == Gemini && (len(s.order) > 0 || s.From == Responses && s.usage != nil) {
		frames, err := s.flushCalls(info, 0)
		if err != nil {
			return nil, s.usage, err
		}
		out = append(out, frames...)
		finishFrames, err := s.write(info, event{part: part{kind: "finish", text: "stop"}})
		if err != nil {
			return nil, s.usage, err
		}
		out = append(out, finishFrames...)
		if s.From == Responses && s.usage != nil {
			out = append(out, oaichat.GeminiOutput(nil, s.usage, info))
		}
		return out, s.usage, nil
	}
	if !s.finished && s.To == Chat && s.From == Gemini {
		frames, err := s.write(info, event{part: part{kind: "finish", text: "stop"}})
		if err != nil {
			return nil, s.usage, err
		}
		out = append(out, frames...)
	}
	if s.Writer != nil {
		var events []oaichat.ChatToResponsesStreamEvent
		token := s.token(info)
		if token != "" {
			events = s.Writer.EncryptedReasoning(token)
		}
		events = append(events, oaichat.FinalizeChatCompletionsStreamToResponses(s.Writer)...)
		for _, e := range events {
			if token != "" && e.Payload.Response != nil && e.Type != "response.created" {
				e.Payload.Response.Output = append(e.Payload.Response.Output, dto.ResponsesOutput{Type: "reasoning", ID: s.Writer.ID + "_context", EncryptedContent: token, Status: "completed"})
			}
			out = append(out, e)
		}
	}
	if s.To == Chat && s.IncludeUsage && s.usage != nil {
		out = append(out, &dto.ChatCompletionsStreamResponse{Id: s.ID, Model: s.Model, Created: s.Created, Object: "chat.completion.chunk", Choices: []dto.ChatCompletionsStreamResponseChoice{}, Usage: s.usage})
	}
	return out, s.usage, nil
}

func (s *Stream) hasCall(choice int) bool {
	for _, key := range s.order {
		if key[0] == choice {
			return true
		}
	}
	return false
}
