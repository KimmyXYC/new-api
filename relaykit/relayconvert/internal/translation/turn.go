// Package translation contains the content and event model shared by the text protocols.
// The wire adapters own field presence, while a turn owns ordered assistant content.
package translation

import (
	"encoding/json"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
)

const (
	Chat      = types.RelayFormatOpenAI
	Responses = types.RelayFormatOpenAIResponses
	Claude    = types.RelayFormatClaude
	Gemini    = types.RelayFormatGemini
)

type part struct {
	annotations  []any
	custom       string
	detail       string
	isError      bool
	cacheControl json.RawMessage
	citations    json.RawMessage
	docTitle     string
	docContext   string
	raw          json.RawMessage
	resultMedia  []part

	kind, text, id, name, signature string
	args                            any
	media                           *dto.GeminiInlineData
	file                            *dto.GeminiFileData
	index                           int
}
type turn struct {
	restored bool
	role     string
	parts    []part
	token    string
}

func isClaudeNativeToolBlock(kind string) bool {
	switch kind {
	case "server_tool_use",
		"web_search_tool_result",
		"web_fetch_tool_result",
		"code_execution_tool_result",
		"bash_code_execution_tool_result",
		"text_editor_code_execution_tool_result",
		"tool_search_tool_result",
		"mcp_tool_use",
		"mcp_tool_result":
		return true
	}
	return false
}

func isResponsesNativeToolItem(kind string) bool {
	switch kind {
	case "web_search_call",
		"file_search_call",
		"code_interpreter_call",
		"mcp_call",
		"mcp_list_tools",
		"mcp_approval_request",
		"image_generation_call":
		return true
	}
	return false
}

func formatDocText(p part) string {
	if p.docTitle == "" {
		return p.text
	}
	return "<document title=\"" + p.docTitle + "\">\n" + p.text + "\n</document>"
}

func audioMime(format string) string {
	f := strings.ToLower(strings.TrimSpace(format))
	switch f {
	case "mp3", "mpeg":
		return "audio/mpeg"
	case "wav":
		return "audio/wav"
	case "":
		return "audio/wav"
	default:
		if strings.HasPrefix(f, "audio/") {
			return f
		}
		return "audio/" + f
	}
}

func audioFormatFromMime(mime string) string {
	m := strings.ToLower(strings.TrimSpace(mime))
	switch m {
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/wav", "audio/x-wav":
		return "wav"
	default:
		return strings.TrimPrefix(m, "audio/")
	}
}

func raw(v any) json.RawMessage    { b, _ := kitutil.Marshal(v); return b }
func str(v json.RawMessage) string { var s string; _ = kitutil.Unmarshal(v, &s); return s }
func arguments(s string) any {
	var a any
	if kitutil.UnmarshalUseNumber([]byte(s), &a) != nil || a == nil {
		return map[string]any{}
	}
	return a
}
func (t *turn) add(p part) {
	if p.kind == "text" && p.text == "" && p.signature == "" {
		return
	}
	t.parts = append(t.parts, p)
}
func (t *turn) gemini(parts []dto.GeminiPart) {
	for _, b := range parts {
		p := part{kind: "text", text: b.Text, signature: str(b.ThoughtSignature)}
		if gateway(p.signature) {
			t.token = p.signature
			p.signature = ""
		}
		switch {
		case b.FunctionCall != nil:
			c := b.FunctionCall
			p.kind, p.id, p.name, p.args = "call", c.ID, c.FunctionName, c.Arguments
		case b.FunctionResponse != nil:
			c := b.FunctionResponse
			p.kind, p.id, p.name, p.args = "result", str(c.ID), c.Name, c.Response
			if len(c.Response) == 1 && c.Response["error"] != nil {
				p.isError = true
			}
			if len(c.Parts) > 0 {
				var nested []dto.GeminiPart
				if kitutil.Unmarshal(c.Parts, &nested) == nil {
					for _, np := range nested {
						if np.InlineData != nil || np.FileData != nil {
							p.resultMedia = append(p.resultMedia, part{kind: "media", media: np.InlineData, file: np.FileData})
						}
					}
				}
			}
		case b.InlineData != nil || b.FileData != nil:
			p.kind, p.media, p.file = "media", b.InlineData, b.FileData
		case b.ExecutableCode != nil:
			p.text = "```" + b.ExecutableCode.Language + "\n" + b.ExecutableCode.Code + "\n```"
		case b.CodeExecutionResult != nil:
			p.text = "```output\n" + b.CodeExecutionResult.Output + "\n```"
		case b.Thought:
			p.kind = "thinking"
		}
		t.add(p)
	}
}
func (t *turn) claude(blocks []dto.ClaudeMediaMessage) {
	t.claudeWithNative(blocks, false)
}
func (t *turn) claudeWithNative(blocks []dto.ClaudeMediaMessage, captureNative bool) {
	for _, b := range blocks {
		p := part{kind: b.Type, text: b.GetText(), signature: b.Signature, cacheControl: b.CacheControl, citations: b.Citations}
		switch b.Type {
		case "thinking":
			if b.Thinking != nil {
				p.text = *b.Thinking
			}
		case "redacted_thinking":
			if gateway(b.Data) {
				t.token = b.Data
				continue
			}
			p.signature = b.Data
		case "tool_use":
			p.kind, p.id, p.name, p.args = "call", b.Id, b.Name, b.Input
		case "tool_result":
			p.kind, p.id, p.args, p.name = "result", b.ToolUseId, b.Content, b.Name
			p.isError = b.IsError != nil && *b.IsError
		case "image", "document":
			if b.Source == nil {
				continue
			}
			p.docTitle, p.docContext = b.Title, b.Context
			if b.Type == "document" && b.Source.Type == "text" {
				data, _ := b.Source.Data.(string)
				p.kind = "doc_text"
				p.text = data
				p.custom = b.Source.MediaType
				break
			}
			p.kind = "media"
			if b.Source.Type == "url" {
				mime := b.Source.MediaType
				if mime == "" && b.Type == "image" {
					mime = "image/*"
				}
				p.file = &dto.GeminiFileData{FileUri: b.Source.Url, MimeType: mime}
			} else {
				data, _ := b.Source.Data.(string)
				p.media = &dto.GeminiInlineData{Data: data, MimeType: b.Source.MediaType}
			}
		case "text":
		default:
			if captureNative && isClaudeNativeToolBlock(b.Type) {
				t.add(part{kind: "native_block", raw: raw(b)})
			}
			continue
		}
		t.add(p)
	}
}
func (t *turn) chat(m dto.Message) {
	var details []struct{ Type, Data string }
	_ = kitutil.Unmarshal(m.ReasoningDetails, &details)
	for _, d := range details {
		if d.Type == "reasoning.encrypted" {
			if gateway(d.Data) {
				t.token = d.Data
			} else {
				t.add(part{kind: "encrypted", signature: d.Data})
			}
		}
	}
	if s := m.GetReasoningContent(); s != "" {
		t.add(part{kind: "thinking", text: s})
	}
	if m.Refusal != nil && *m.Refusal != "" {
		t.add(part{kind: "refusal", text: *m.Refusal})
	}
	t.add(part{kind: "text", text: m.StringContent()})
	for _, c := range m.ParseToolCalls() {
		t.add(part{kind: "call", id: c.ID, name: c.Function.Name, args: arguments(c.Function.Arguments)})
	}
}
func (t *turn) response(b dto.ResponsesOutput) {
	t.responseWithNative(b, false)
}
func (t *turn) responseWithNative(b dto.ResponsesOutput, captureNative bool) {
	switch b.Type {
	case "reasoning":
		if gateway(b.EncryptedContent) {
			t.token = b.EncryptedContent
		} else if b.EncryptedContent != "" {
			t.add(part{kind: "encrypted", id: b.ID, signature: b.EncryptedContent})
		}
		for _, s := range b.Summary {
			t.add(part{kind: "thinking", text: s.Text})
		}
	case "function_call", "custom_tool_call":
		a := str(b.Arguments)
		if a == "" {
			a = string(b.Arguments)
		}
		id := b.CallId
		if id == "" {
			id = b.ID
		}
		name := convmeta.NamespacedToolName(b.Namespace, b.Name)
		q := part{kind: "call", id: id, name: name, args: arguments(a)}
		if b.Type == "custom_tool_call" {
			q.custom = b.InputString()
			q.args = map[string]any{"input": q.custom}
		}
		t.add(q)
	case "message", "":
		for _, c := range b.Content {
			if c.Type == "refusal" {
				refusal := c.Refusal
				if refusal == "" {
					refusal = c.Text
				}
				if refusal != "" {
					t.add(part{kind: "refusal", text: refusal})
				}
				continue
			}
			t.add(part{kind: "text", text: c.Text, annotations: c.Annotations})
		}
	default:
		if captureNative && isResponsesNativeToolItem(b.Type) {
			t.add(part{kind: "native_block", raw: raw(b)})
		}
	}
}
func (t turn) text(kind string) string {
	var s strings.Builder
	for _, p := range t.parts {
		if p.kind == kind {
			s.WriteString(p.text)
		}
	}
	return s.String()
}

func (t *turn) renderInlineMedia() {
	for i, p := range t.parts {
		if p.kind != "media" || p.media == nil {
			continue
		}
		label := "[media]"
		if strings.HasPrefix(p.media.MimeType, "image/") {
			label = "![image]"
		}
		t.parts[i] = part{kind: "text", text: label + "(data:" + p.media.MimeType + ";base64," + p.media.Data + ")"}
	}
}
