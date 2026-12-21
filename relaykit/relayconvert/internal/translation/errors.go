package translation

import (
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/types"
)

// Only classify known protocol errors. Free-form upstream messages can contain
// credentials. Transport status, retry and channel decisions belong to the host.
func protocolError(v any, target types.RelayFormat) any {
	var kinds []string
	switch x := v.(type) {
	case *dto.ClaudeResponse:
		if e := x.GetClaudeError(); e != nil {
			kinds = append(kinds, e.Type)
		} else if x.Type != "error" {
			return nil
		}
	case *dto.OpenAITextResponse:
		e := x.GetOpenAIError()
		if e == nil {
			return nil
		}
		if code, ok := e.Code.(string); ok && code != "" {
			kinds = append(kinds, code)
		}
		kinds = append(kinds, e.Type)
	case *dto.OpenAIResponsesResponse:
		if e := x.GetOpenAIError(); e != nil {
			if code, ok := e.Code.(string); ok && code != "" {
				kinds = append(kinds, code)
			}
			kinds = append(kinds, e.Type)
		} else if str(x.Status) != "failed" {
			return nil
		}
	case *dto.GeminiChatResponse:
		if x.Error == nil {
			return nil
		}
		kinds = append(kinds, x.Error.Status)
	default:
		return nil
	}
	code, status, chat, claude, message := 502, "INTERNAL", "server_error", "api_error", "Upstream request failed"
	for _, kind := range kinds {
		switch strings.ToLower(kind) {
		case "rate_limit_error", "rate_limit_exceeded", "resource_exhausted", "insufficient_quota":
			code, status, chat, claude, message = 429, "RESOURCE_EXHAUSTED", "rate_limit_error", "rate_limit_error", "Rate limit exceeded"
		case "invalid_request_error", "invalid_argument", "context_length_exceeded", "invalid_prompt", "content_policy_violation", "moderation_blocked":
			code, status, chat, claude, message = 400, "INVALID_ARGUMENT", "invalid_request_error", "invalid_request_error", "Invalid request"
		case "authentication_error", "unauthenticated":
			code, status, chat, claude, message = 401, "UNAUTHENTICATED", "authentication_error", "authentication_error", "Authentication failed"
		case "permission_error", "permission_denied":
			code, status, chat, claude, message = 403, "PERMISSION_DENIED", "permission_error", "permission_error", "Permission denied"
		case "not_found_error", "not_found":
			code, status, chat, claude, message = 404, "NOT_FOUND", "not_found_error", "not_found_error", "Resource not found"
		case "overloaded_error", "unavailable":
			code, status, claude, message = 503, "UNAVAILABLE", "overloaded_error", "Upstream unavailable"
		default:
			continue
		}
		break
	}
	switch target {
	case Claude:
		return &dto.ClaudeResponse{Type: "error", Error: types.ClaudeError{Type: claude, Message: message}}
	case Gemini:
		return &dto.GeminiChatResponse{Error: &dto.GeminiResponseError{Code: code, Status: status, Message: message}}
	case Responses:
		return &dto.OpenAIResponsesResponse{Object: "response", Status: raw("failed"), Error: types.OpenAIError{Type: chat, Code: chat, Message: message}}
	default:
		return &dto.OpenAITextResponse{Error: types.OpenAIError{Type: chat, Code: chat, Message: message}}
	}
}
