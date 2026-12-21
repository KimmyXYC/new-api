package relayconvert

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSignedAssistantHistory(t *testing.T) {
	const model = "upstream"
	key := func() ([]byte, error) { return bytes.Repeat([]byte{1}, 32), nil }
	for _, client := range allFormats() {
		t.Run(string(client), func(t *testing.T) {
			info := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: model, ChannelID: 1, Options: &convmeta.Options{TurnKey: key}}
			var upstream types.RelayFormat = types.RelayFormatClaude
			var native any = claudeStreamChunk(`{"type":"message","role":"assistant","content":[{"type":"thinking","thinking":"reason","signature":"original-signature"},{"type":"text","text":"visible"},{"type":"tool_use","id":"call_1","name":"lookup","input":{"x":"y"}}],"stop_reason":"tool_use"}`)
			if client == types.RelayFormatClaude {
				upstream = types.RelayFormatGemini
				native = geminiStreamChunk(`{"candidates":[{"content":{"role":"model","parts":[{"text":"visible"},{"functionCall":{"id":"call_1","name":"lookup","args":{"x":"y"}},"thoughtSignature":"original-signature"}]},"finishReason":"STOP"}]}`)
			}
			response, err := ConvertResponse(nil, info, client, native)
			require.NoError(t, err)
			require.Len(t, response.Steps, 1)
			var history any
			var request any
			switch v := response.Value.(type) {
			case *dto.OpenAITextResponse:
				history = map[string]any{"model": model, "max_tokens": 100, "messages": []any{v.Choices[0].Message, map[string]string{"role": "tool", "tool_call_id": "call_1", "content": "ok"}}}
				request = &dto.GeneralOpenAIRequest{}
			case *dto.OpenAIResponsesResponse:
				history = map[string]any{"model": model, "max_output_tokens": 100, "input": v.Output}
				request = &dto.OpenAIResponsesRequest{}
			case *dto.ClaudeResponse:
				history = map[string]any{"model": model, "messages": []any{dto.ClaudeMessage{Role: "assistant", Content: v.Content}}}
				request = &dto.ClaudeRequest{}
			case *dto.GeminiChatResponse:
				history = map[string]any{"contents": []dto.GeminiChatContent{v.Candidates[0].Content}, "generationConfig": map[string]int{"maxOutputTokens": 100}}
				request = &dto.GeminiChatRequest{}
			}
			wire, err := kitutil.Marshal(history)
			require.NoError(t, err)
			require.Contains(t, string(wire), "TkFU")
			info.ChannelID = 9
			for _, tc := range []string{"valid", "tamper", "edited", "different model", "different user", "unavailable", "missing"} {
				t.Run(tc, func(t *testing.T) {
					info.UpstreamModelName = model
					info.Options.TurnKey = key
					data := string(wire)
					switch tc {
					case "tamper":
						data = strings.Replace(data, "TkFU", "TkFUAA", 1)
					case "edited":
						data = strings.Replace(data, "visible", "changed", 1)
					case "different model":
						info.UpstreamModelName = "other"
					case "different user":
						info.Options.TurnKey = func() ([]byte, error) { return bytes.Repeat([]byte{2}, 32), nil }
					case "unavailable":
						info.Options.TurnKey = func() ([]byte, error) { return nil, errors.New("unavailable") }
					case "missing":
						info.Options.TurnKey = nil
					}
					require.NoError(t, kitutil.UnmarshalJsonStr(data, request))
					result, err := ConvertRequest(nil, info, upstream, request)
					require.NoError(t, err)
					encoded, err := kitutil.Marshal(result.Value)
					require.NoError(t, err)
					assert.NotContains(t, string(encoded), "TkFU")
					assert.Equal(t, tc == "valid", bytes.Contains(encoded, []byte("original-signature")), "%s", encoded)
				})
			}
		})
	}
}
func TestTranslatedParallelStream(t *testing.T) {
	info := goldenInfo()
	state, e := NewResponseStreamState(types.RelayFormatOpenAI, types.RelayFormatGemini, ResponseStreamOptions{})
	require.NoError(t, e)
	for _, data := range []string{
		`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"one","arguments":"{\"x\":"}},{"index":1,"id":"b","function":{"name":"two","arguments":"{\"y\":"}}]}}]}`,
		`{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}},{"index":0,"function":{"arguments":"1}"}}]}}]}`,
	} {
		_, err := ConvertStreamResponseChunk(nil, info, state, chatStreamChunk(data))
		require.NoError(t, err)
	}
	finish := chatStreamChunk(`{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`)
	results, err := ConvertStreamResponseChunk(nil, info, state, finish)
	require.NoError(t, err)
	require.Len(t, results, 3)
	for i, id := range []string{"a", "b"} {
		call := results[i].Value.(*dto.GeminiChatResponse).Candidates[0].Content.Parts[0].FunctionCall
		require.NotNil(t, call)
		assert.Equal(t, id, call.ID)
		assert.Equal(t, []any{map[string]any{"x": float64(1)}, map[string]any{"y": float64(2)}}[i], call.Arguments)
	}
	duplicate, err := ConvertStreamResponseChunk(nil, info, state, finish)
	require.NoError(t, err)
	assert.Empty(t, duplicate)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = FinalizeStreamResponse(ctx, info, state)
	require.ErrorIs(t, err, context.Canceled)
}

func TestSignedAssistantHistoryStreamingAndMultiTurn(t *testing.T) {
	const model = "upstream"
	key := func() ([]byte, error) { return bytes.Repeat([]byte{7}, 32), nil }

	t.Run("streaming carriers round-trip", func(t *testing.T) {
		for _, client := range allFormats() {
			t.Run(string(client), func(t *testing.T) {
				info := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: model, ChannelID: 1, Options: &convmeta.Options{TurnKey: key}}
				var upstream types.RelayFormat = types.RelayFormatClaude
				chunks := []any{
					claudeStreamChunk(`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"upstream","content":[],"usage":{"input_tokens":5,"output_tokens":0}}}`),
					claudeStreamChunk(`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`),
					claudeStreamChunk(`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"step"}}`),
					claudeStreamChunk(`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"stream-sig-1"}}`),
					claudeStreamChunk(`{"type":"content_block_stop","index":0}`),
					claudeStreamChunk(`{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`),
					claudeStreamChunk(`{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"answer"}}`),
					claudeStreamChunk(`{"type":"content_block_stop","index":1}`),
					claudeStreamChunk(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`),
					claudeStreamChunk(`{"type":"message_stop"}`),
				}
				if client == types.RelayFormatClaude {
					upstream = types.RelayFormatGemini
					chunks = []any{
						geminiStreamChunk(`{"candidates":[{"content":{"role":"model","parts":[{"text":"answer","thoughtSignature":"stream-sig-1"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3,"totalTokenCount":8}}`),
					}
				}
				state, err := NewResponseStreamState(upstream, client, ResponseStreamOptions{ID: "resp_1", Model: model, Created: 1700000000})
				require.NoError(t, err)
				var emitted []any
				for _, chunk := range chunks {
					res, err := ConvertStreamResponseChunk(nil, info, state, chunk)
					require.NoError(t, err)
					for _, r := range res {
						emitted = append(emitted, r.Value)
					}
				}
				final, err := FinalizeStreamResponse(nil, info, state)
				require.NoError(t, err)
				for _, r := range final {
					emitted = append(emitted, r.Value)
				}

				var request any
				switch client {
				case types.RelayFormatOpenAI:
					var reasoningDetails []byte
					var content, reasoning strings.Builder
					for _, e := range emitted {
						c := e.(*dto.ChatCompletionsStreamResponse)
						if len(c.Choices) == 0 {
							continue
						}
						d := c.Choices[0].Delta
						content.WriteString(d.GetContentString())
						reasoning.WriteString(d.GetReasoningContent())
						if len(d.ReasoningDetails) > 0 {
							reasoningDetails = d.ReasoningDetails
						}
					}
					require.Contains(t, string(reasoningDetails), "TkFU")
					r := reasoning.String()
					request = &dto.GeneralOpenAIRequest{Model: model, MaxTokens: kitutil.GetPointer(uint(100)), Messages: []dto.Message{
						{Role: "user", Content: "q1"},
						{Role: "assistant", Content: content.String(), ReasoningContent: &r, ReasoningDetails: reasoningDetails},
						{Role: "user", Content: "q2"},
					}}
				case types.RelayFormatOpenAIResponses:
					var output []dto.ResponsesOutput
					for _, e := range emitted {
						ev := e.(ChatToResponsesStreamEvent)
						if ev.Type == "response.completed" && ev.Payload.Response != nil {
							output = ev.Payload.Response.Output
						}
					}
					rawOut, err := kitutil.Marshal(output)
					require.NoError(t, err)
					require.Contains(t, string(rawOut), "TkFU")
					req := &dto.OpenAIResponsesRequest{}
					require.NoError(t, kitutil.UnmarshalJsonStr(`{"model":"upstream","max_output_tokens":100,"input":`+string(rawOut)+`}`, req))
					request = req
				case types.RelayFormatClaude:
					var blocks []dto.ClaudeMediaMessage
					for _, e := range emitted {
						ev := e.(*dto.ClaudeResponse)
						if ev.Type == "content_block_start" && ev.ContentBlock != nil {
							blocks = append(blocks, *ev.ContentBlock)
						} else if ev.Type == "content_block_delta" && ev.Delta != nil && len(blocks) > 0 {
							last := &blocks[len(blocks)-1]
							if ev.Delta.Type == "text_delta" {
								last.SetText(last.GetText() + ev.Delta.GetText())
							}
						}
					}
					wire, err := kitutil.Marshal(blocks)
					require.NoError(t, err)
					require.Contains(t, string(wire), "TkFU")
					request = &dto.ClaudeRequest{Model: model, Messages: []dto.ClaudeMessage{{Role: "assistant", Content: blocks}, {Role: "user", Content: "q2"}}}
				case types.RelayFormatGemini:
					var parts []dto.GeminiPart
					for _, e := range emitted {
						g := e.(*dto.GeminiChatResponse)
						for _, c := range g.Candidates {
							parts = append(parts, c.Content.Parts...)
						}
					}
					wire, err := kitutil.Marshal(parts)
					require.NoError(t, err)
					require.Contains(t, string(wire), "TkFU")
					request = &dto.GeminiChatRequest{
						Contents:         []dto.GeminiChatContent{{Role: "user", Parts: []dto.GeminiPart{{Text: "q1"}}}, {Role: "model", Parts: parts}, {Role: "user", Parts: []dto.GeminiPart{{Text: "q2"}}}},
						GenerationConfig: dto.GeminiChatGenerationConfig{MaxOutputTokens: kitutil.GetPointer(uint(100))},
					}
				}

				info.ChannelID = 42
				converted, err := ConvertRequest(nil, info, upstream, request)
				require.NoError(t, err)
				encoded, err := kitutil.Marshal(converted.Value)
				require.NoError(t, err)
				assert.NotContains(t, string(encoded), "TkFU")
				assert.Contains(t, string(encoded), "stream-sig-1")
			})
		}
	})

	t.Run("multi-turn independent recovery", func(t *testing.T) {
		info := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: model, Options: &convmeta.Options{TurnKey: key}}
		r1, err := ConvertResponse(nil, info, types.RelayFormatOpenAI, claudeStreamChunk(`{"type":"message","role":"assistant","content":[{"type":"thinking","thinking":"t1","signature":"sig-turn-1"},{"type":"text","text":"a1"}],"stop_reason":"end_turn"}`))
		require.NoError(t, err)
		r2, err := ConvertResponse(nil, info, types.RelayFormatOpenAI, claudeStreamChunk(`{"type":"message","role":"assistant","content":[{"type":"thinking","thinking":"t2","signature":"sig-turn-2"},{"type":"text","text":"a2"}],"stop_reason":"end_turn"}`))
		require.NoError(t, err)

		m1 := r1.Value.(*dto.OpenAITextResponse).Choices[0].Message
		m2 := r2.Value.(*dto.OpenAITextResponse).Choices[0].Message

		req := &dto.GeneralOpenAIRequest{Model: model, MaxTokens: kitutil.GetPointer(uint(100)), Messages: []dto.Message{
			{Role: "user", Content: "u1"},
			m1,
			{Role: "user", Content: "u2"},
			m2,
			{Role: "user", Content: "u3"},
		}}
		out, err := ConvertRequest(nil, info, types.RelayFormatClaude, req)
		require.NoError(t, err)
		encoded, err := kitutil.Marshal(out.Value)
		require.NoError(t, err)
		assert.Contains(t, string(encoded), "sig-turn-1")
		assert.Contains(t, string(encoded), "sig-turn-2")

		// Editing turn 1 invalidates only turn 1; turn 2 still recovers.
		edited := m1
		edited.Content = "tampered-a1"
		req.Messages[1] = edited
		out, err = ConvertRequest(nil, info, types.RelayFormatClaude, req)
		require.NoError(t, err)
		encoded, err = kitutil.Marshal(out.Value)
		require.NoError(t, err)
		assert.NotContains(t, string(encoded), "sig-turn-1")
		assert.Contains(t, string(encoded), "sig-turn-2")
	})
}

func TestProtocolErrorTranslation(t *testing.T) {
	const secret = "sk-live-secret-do-not-leak"
	sources := []struct {
		name string
		body any
		want string
	}{
		{
			name: "claude_rate_limit",
			body: &dto.ClaudeResponse{Type: "error", Error: types.ClaudeError{Type: "rate_limit_error", Message: secret}},
			want: "rate_limit",
		},
		{
			name: "gemini_invalid_argument",
			body: &dto.GeminiChatResponse{Error: &dto.GeminiResponseError{Code: 400, Status: "INVALID_ARGUMENT", Message: secret}},
			want: "invalid",
		},
		{
			name: "chat_context_length_code",
			body: &dto.OpenAITextResponse{Error: types.OpenAIError{Type: "requests", Code: "context_length_exceeded", Message: secret}},
			want: "invalid",
		},
		{
			name: "responses_auth_error",
			body: &dto.OpenAIResponsesResponse{Status: []byte(`"failed"`), Error: types.OpenAIError{Type: "authentication_error", Message: secret}},
			want: "auth",
		},
		{
			name: "claude_overloaded",
			body: &dto.ClaudeResponse{Type: "error", Error: types.ClaudeError{Type: "overloaded_error", Message: secret}},
			want: "overloaded",
		},
	}

	for _, src := range sources {
		from, err := inferResponseRelayFormat(src.body)
		require.NoError(t, err)
		for _, to := range allFormats() {
			if from == to {
				continue
			}
			t.Run(src.name+"_to_"+string(to), func(t *testing.T) {
				res, err := ConvertResponse(nil, goldenInfo(), to, src.body)
				require.NoError(t, err)
				wire, err := kitutil.Marshal(res.Value)
				require.NoError(t, err)
				assert.NotContains(t, string(wire), secret)
				switch out := res.Value.(type) {
				case *dto.ClaudeResponse:
					require.Equal(t, "error", out.Type)
					require.NotNil(t, out.GetClaudeError())
					assert.NotEmpty(t, out.GetClaudeError().Type)
				case *dto.GeminiChatResponse:
					require.NotNil(t, out.Error)
					assert.GreaterOrEqual(t, out.Error.Code, 400)
				case *dto.OpenAITextResponse:
					require.NotNil(t, out.GetOpenAIError())
					assert.NotEmpty(t, out.GetOpenAIError().Type)
				case *dto.OpenAIResponsesResponse:
					require.NotNil(t, out.GetOpenAIError())
					assert.Equal(t, `"failed"`, string(out.Status))
				default:
					t.Fatalf("unexpected translated error type %T", res.Value)
				}
			})
		}
	}
}

func TestTranslationEdgeCasesAndBillingProvenance(t *testing.T) {
	info := goldenInfo()

	t.Run("empty assistant message and unsigned thinking are not replayed", func(t *testing.T) {
		thinking := "private scratchpad"
		req := &dto.GeneralOpenAIRequest{
			Model:     "claude-test",
			MaxTokens: kitutil.GetPointer(uint(100)),
			Messages: []dto.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: ""},
				{Role: "assistant", Content: "", ReasoningContent: &thinking},
				{Role: "user", Content: "follow up"},
			},
		}
		res, err := ConvertRequest(nil, info, types.RelayFormatClaude, req)
		require.NoError(t, err)
		out := res.Value.(*dto.ClaudeRequest)
		// Empty assistant turns are dropped and the two resulting adjacent user turns merge into one.
		require.Len(t, out.Messages, 1)
		assert.Equal(t, "user", out.Messages[0].Role)
		blocks, ok := out.Messages[0].Content.([]dto.ClaudeMediaMessage)
		require.True(t, ok)
		require.Len(t, blocks, 2)
		assert.Equal(t, "hi", blocks[0].GetText())
		assert.Equal(t, "follow up", blocks[1].GetText())
		wire, err := kitutil.Marshal(out)
		require.NoError(t, err)
		assert.NotContains(t, string(wire), thinking)
	})

	t.Run("out-of-order tool results pair by call_id and report orphans", func(t *testing.T) {
		req := &dto.GeneralOpenAIRequest{
			Model: "gemini-test",
			Messages: []dto.Message{
				{Role: "user", Content: "check both"},
				{Role: "assistant", ToolCalls: []byte(`[{"id":"c1","type":"function","function":{"name":"alpha","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"beta","arguments":"{}"}}]`)},
				{Role: "tool", ToolCallId: "c2", Content: "res-b"},
				{Role: "tool", ToolCallId: "c1", Content: "res-a"},
				{Role: "tool", ToolCallId: "orphan", Content: "res-x"},
			},
		}
		res, err := ConvertRequest(nil, info, types.RelayFormatGemini, req)
		require.NoError(t, err)
		out := res.Value.(*dto.GeminiChatRequest)
		require.Len(t, out.Contents, 3)
		parts := out.Contents[2].Parts
		require.Len(t, parts, 3)
		assert.Equal(t, "beta", parts[0].FunctionResponse.Name)
		assert.Equal(t, "alpha", parts[1].FunctionResponse.Name)
		hasOrphanDiag := false
		for _, d := range res.Diagnostics {
			if d.Code == "orphan_tool_result" {
				hasOrphanDiag = true
			}
		}
		assert.True(t, hasOrphanDiag)
	})

	t.Run("mid-stream abort finalizes cleanly and deduplicates responses sequence", func(t *testing.T) {
		state, err := NewResponseStreamState(types.RelayFormatOpenAIResponses, types.RelayFormatClaude, ResponseStreamOptions{ID: "resp_1", Model: "m"})
		require.NoError(t, err)
		seq1 := 1
		ev1 := responsesStreamChunk(`{"type":"response.output_text.delta","output_index":0,"delta":"hi"}`)
		ev1.SequenceNumber = &seq1
		r1, err := ConvertStreamResponseChunk(nil, info, state, ev1)
		require.NoError(t, err)
		require.NotEmpty(t, r1)
		// Duplicate sequence number is ignored.
		dup, err := ConvertStreamResponseChunk(nil, info, state, ev1)
		require.NoError(t, err)
		assert.Empty(t, dup)
		// Abrupt EOF without response.completed still closes Claude blocks and stops once.
		fin1, err := FinalizeStreamResponse(nil, info, state)
		require.NoError(t, err)
		require.NotEmpty(t, fin1)
		assert.Equal(t, "message_stop", fin1[len(fin1)-1].Value.(*dto.ClaudeResponse).Type)
		fin2, err := FinalizeStreamResponse(nil, info, state)
		require.NoError(t, err)
		assert.Empty(t, fin2)
	})

	t.Run("streaming preserves original claude cache and server tool billing usage", func(t *testing.T) {
		state, err := NewResponseStreamState(types.RelayFormatClaude, types.RelayFormatGemini, ResponseStreamOptions{Model: "claude-test"})
		require.NoError(t, err)
		chunks := []any{
			claudeStreamChunk(`{"type":"message_start","message":{"id":"msg_bill","type":"message","role":"assistant","model":"claude-test","content":[],"usage":{"input_tokens":100,"cache_read_input_tokens":40,"cache_creation_input_tokens":30,"cache_creation":{"ephemeral_5m_input_tokens":10,"ephemeral_1h_input_tokens":20},"output_tokens":0}}}`),
			claudeStreamChunk(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
			claudeStreamChunk(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`),
			claudeStreamChunk(`{"type":"content_block_stop","index":0}`),
			claudeStreamChunk(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":25,"server_tool_use":{"web_search_requests":2}}}`),
			claudeStreamChunk(`{"type":"message_stop"}`),
		}
		for _, chunk := range chunks {
			_, err := ConvertStreamResponseChunk(nil, info, state, chunk)
			require.NoError(t, err)
		}
		_, err = FinalizeStreamResponse(nil, info, state)
		require.NoError(t, err)
		u := state.Usage()
		require.NotNil(t, u)
		require.NotNil(t, u.BillingUsage)
		require.NotNil(t, u.BillingUsage.ClaudeUsage)
		assert.Equal(t, 100, u.BillingUsage.ClaudeUsage.InputTokens)
		assert.Equal(t, 40, u.BillingUsage.ClaudeUsage.CacheReadInputTokens)
		assert.Equal(t, 30, u.BillingUsage.ClaudeUsage.CacheCreationInputTokens)
		assert.Equal(t, 10, u.BillingUsage.ClaudeUsage.GetCacheCreation5mTokens())
		assert.Equal(t, 20, u.BillingUsage.ClaudeUsage.GetCacheCreation1hTokens())
		assert.Equal(t, 25, u.BillingUsage.ClaudeUsage.OutputTokens)
		require.NotNil(t, u.BillingUsage.ClaudeUsage.ServerToolUse)
		assert.Equal(t, 2, u.BillingUsage.ClaudeUsage.ServerToolUse.WebSearchRequests)
	})
}

func TestGeminiToolAndResponseSchemaCompatibility(t *testing.T) {
	jsonSchemaInfo := func(enabled bool) *convmeta.Values {
		return &convmeta.Values{
			ChannelMetaAttached: true,
			UpstreamModelName:   "gemini-test",
			Options: &convmeta.Options{
				Gemini: convmeta.GeminiOptions{
					SupportsJSONSchema: func(string) bool { return enabled },
				},
			},
		}
	}

	convertTool := func(t *testing.T, enabled bool, paramsJSON string) (map[string]any, []types.ConversionDiagnostic) {
		t.Helper()
		req := &dto.GeneralOpenAIRequest{
			Model:    "gemini-test",
			Messages: []dto.Message{{Role: "user", Content: "hi"}},
			Tools: []dto.ToolCallRequest{{
				Type: "function",
				Function: dto.FunctionRequest{
					Name:       "task",
					Parameters: []byte(paramsJSON),
				},
			}},
		}
		res, err := ConvertRequest(nil, jsonSchemaInfo(enabled), types.RelayFormatGemini, req)
		require.NoError(t, err)
		geminiReq := res.Value.(*dto.GeminiChatRequest)
		var groups []struct {
			FunctionDeclarations []map[string]any `json:"functionDeclarations"`
		}
		require.NoError(t, kitutil.Unmarshal(geminiReq.Tools, &groups))
		require.Len(t, groups, 1)
		require.Len(t, groups[0].FunctionDeclarations, 1)
		return groups[0].FunctionDeclarations[0], res.Diagnostics
	}

	const taskSchema = `{
		"type":"object",
		"properties":{
			"tasks":{
				"type":"array",
				"items":{
					"type":"object",
					"properties":{
						"outputSchema":{"anyOf":[{"type":"object"},{"type":"boolean"},{"type":"string"},{"type":"null"}]}
					}
				}
			}
		},
		"additionalProperties":false
	}`

	t.Run("routes OpenAPI-incompatible schemas to parametersJsonSchema when supported", func(t *testing.T) {
		cases := []struct {
			name   string
			schema string
		}{
			{name: "anyOf with null branch", schema: taskSchema},
			{name: "untyped property schema", schema: `{"type":"object","properties":{"payload":{"description":"anything"}}}`},
			{name: "empty property schema", schema: `{"type":"object","properties":{"payload":{}}}`},
			{name: "array without items", schema: `{"type":"object","properties":{"tags":{"type":"array"}}}`},
			{name: "nested empty object properties", schema: `{"type":"object","properties":{"meta":{"type":"object","properties":{}}}}`},
			{name: "schema-valued additionalProperties", schema: `{"type":"object","properties":{"labels":{"type":"object","additionalProperties":{"type":"string"}}}}`},
			{name: "unsupported OpenAPI string format", schema: `{"type":"object","properties":{"homepage":{"type":"string","format":"uri"}}}`},
			{name: "empty enum", schema: `{"type":"object","properties":{"mode":{"type":"string","enum":[]}}}`},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				decl, diags := convertTool(t, true, tc.schema)
				assert.Empty(t, diags)
				assert.NotContains(t, decl, "parameters")
				raw, err := kitutil.Marshal(decl["parametersJsonSchema"])
				require.NoError(t, err)
				assert.JSONEq(t, tc.schema, string(raw))
			})
		}
	})

	t.Run("routes all schemas to parametersJsonSchema when supported and cleans for v1", func(t *testing.T) {
		const simpleStrict = `{"type":"object","properties":{"city":{"type":"string","format":"date-time"}},"required":["city"],"additionalProperties":false}`
		decl, diags := convertTool(t, true, simpleStrict)
		assert.Empty(t, diags)
		assert.NotContains(t, decl, "parameters")
		raw, err := kitutil.Marshal(decl["parametersJsonSchema"])
		require.NoError(t, err)
		assert.JSONEq(t, simpleStrict, string(raw))

		declV1, diagsV1 := convertTool(t, false, simpleStrict)
		assert.Empty(t, diagsV1)
		assert.NotContains(t, declV1, "parametersJsonSchema")
		assert.Contains(t, declV1, "parameters")
	})

	t.Run("fallback parameters cleaning eliminates typeless null branches and invalid fields", func(t *testing.T) {
		decl, diags := convertTool(t, false, taskSchema)
		assert.NotEmpty(t, diags)
		assert.NotContains(t, decl, "parametersJsonSchema")
		params := decl["parameters"].(map[string]any)
		tasks := params["properties"].(map[string]any)["tasks"].(map[string]any)
		outputSchema := tasks["items"].(map[string]any)["properties"].(map[string]any)["outputSchema"].(map[string]any)
		assert.Equal(t, true, outputSchema["nullable"])
		branches := outputSchema["anyOf"].([]any)
		require.Len(t, branches, 3)
		for _, branch := range branches {
			m := branch.(map[string]any)
			assert.NotEmpty(t, m["type"])
		}

		// Single-type nullable anyOf collapses to a nullable typed schema.
		decl2, _ := convertTool(t, false, `{"type":"object","properties":{
			"opt":{"description":"optional text","anyOf":[{"type":"string"},{"type":"null"}]},
			"raw":{},
			"nullOnly":{"type":"null"},
			"list":{"type":"array"},
			"emptyObj":{"type":"object","properties":{}},
			"url":{"type":"string","format":"uri"}
		}}`)
		props := decl2["parameters"].(map[string]any)["properties"].(map[string]any)

		opt := props["opt"].(map[string]any)
		assert.Equal(t, "STRING", opt["type"])
		assert.Equal(t, true, opt["nullable"])
		assert.Equal(t, "optional text", opt["description"])
		assert.NotContains(t, opt, "anyOf")

		assert.Equal(t, "STRING", props["raw"].(map[string]any)["type"])
		nullOnly := props["nullOnly"].(map[string]any)
		assert.Equal(t, "STRING", nullOnly["type"])
		assert.Equal(t, true, nullOnly["nullable"])

		list := props["list"].(map[string]any)
		assert.Equal(t, "ARRAY", list["type"])
		assert.Equal(t, "STRING", list["items"].(map[string]any)["type"])

		emptyObj := props["emptyObj"].(map[string]any)
		assert.Equal(t, "OBJECT", emptyObj["type"])
		assert.NotContains(t, emptyObj, "properties")

		urlProp := props["url"].(map[string]any)
		assert.Equal(t, "STRING", urlProp["type"])
		assert.NotContains(t, urlProp, "format")
	})

	t.Run("claude output_config schema forwards to gemini responseSchema or responseJsonSchema", func(t *testing.T) {
		claudeReq := &dto.ClaudeRequest{
			Model:        "gemini-test",
			MaxTokens:    kitutil.GetPointer(uint(100)),
			Messages:     []dto.ClaudeMessage{{Role: "user", Content: "hi"}},
			OutputConfig: []byte(`{"format":{"type":"json_schema","schema":{"type":"object","properties":{"value":{"anyOf":[{"type":"string"},{"type":"null"}]}}}}}`),
		}
		res, err := ConvertRequest(nil, jsonSchemaInfo(true), types.RelayFormatGemini, claudeReq)
		require.NoError(t, err)
		g := res.Value.(*dto.GeminiChatRequest).GenerationConfig
		assert.Equal(t, "application/json", g.ResponseMimeType)
		assert.JSONEq(t, `{"type":"object","properties":{"value":{"anyOf":[{"type":"string"},{"type":"null"}]}}}`, string(g.ResponseJsonSchema))
		assert.Nil(t, g.ResponseSchema)
	})
}

func TestFlowayParityExtensions(t *testing.T) {
	t.Run("tool namespace collision disambiguates and restores original name", func(t *testing.T) {
		info := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: "gpt-test"}
		req := &dto.OpenAIResponsesRequest{
			Model: "gpt-test",
			Input: []byte(`"call mcp"`),
			Tools: []byte(`[
				{"type":"function","name":"mcp__read","parameters":{"type":"object","properties":{"a":{"type":"string"}}}},
				{"type":"namespace","name":"mcp","tools":[{"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}]}
			]`),
		}
		res, err := ConvertRequest(nil, info, types.RelayFormatOpenAI, req)
		require.NoError(t, err)
		chatReq := res.Value.(*dto.GeneralOpenAIRequest)
		require.Len(t, chatReq.Tools, 2)
		assert.Equal(t, "mcp__read", chatReq.Tools[0].Function.Name)
		assert.Equal(t, "mcp__read_2", chatReq.Tools[1].Function.Name)
		require.NotNil(t, info.ResponsesTools)
		ns, orig := info.ResponsesTools.ResponsesToolName("mcp__read_2")
		assert.Equal(t, "mcp", ns)
		assert.Equal(t, "read", orig)

		// Response side restores original namespace and name.
		chatResp := &dto.OpenAITextResponse{
			Id:    "chatcmpl-1",
			Model: "gpt-test",
			Choices: []dto.OpenAITextResponseChoice{{
				Index:        0,
				FinishReason: "tool_calls",
				Message: dto.Message{
					Role:      "assistant",
					ToolCalls: []byte(`[{"id":"call_1","type":"function","function":{"name":"mcp__read_2","arguments":"{\"path\":\"a.txt\"}"}}]`),
				},
			}},
		}
		respRes, err := ConvertResponse(nil, info, types.RelayFormatOpenAIResponses, chatResp)
		require.NoError(t, err)
		out := respRes.Value.(*dto.OpenAIResponsesResponse)
		require.Len(t, out.Output, 1)
		assert.Equal(t, "mcp", out.Output[0].Namespace)
		assert.Equal(t, "read", out.Output[0].Name)
	})

	t.Run("tool_result is_error and multimodal content across claude gemini responses chat", func(t *testing.T) {
		isErr := true
		claudeReq := &dto.ClaudeRequest{
			Model:     "gemini-3-pro",
			MaxTokens: kitutil.GetPointer(uint(100)),
			Messages: []dto.ClaudeMessage{
				{Role: "user", Content: "inspect"},
				{Role: "assistant", Content: []dto.ClaudeMediaMessage{{Type: "tool_use", Id: "call_1", Name: "snap", Input: map[string]any{}}}},
				{Role: "user", Content: []dto.ClaudeMediaMessage{{
					Type:      "tool_result",
					ToolUseId: "call_1",
					IsError:   &isErr,
					Content: []any{
						map[string]any{"type": "text", "text": "boom"},
						map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}},
					},
				}}},
			},
		}
		// Claude -> Gemini 3 embeds inline media in functionResponse.parts and wraps error.
		gInfo := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: "gemini-3-pro"}
		gRes, err := ConvertRequest(nil, gInfo, types.RelayFormatGemini, claudeReq)
		require.NoError(t, err)
		gReq := gRes.Value.(*dto.GeminiChatRequest)
		require.Len(t, gReq.Contents, 3)
		fnResp := gReq.Contents[2].Parts[0].FunctionResponse
		require.NotNil(t, fnResp)
		assert.Equal(t, "boom", fnResp.Response["error"])
		assert.Contains(t, string(fnResp.Parts), "aGVsbG8=")

		// Gemini -> Claude preserves is_error and multimodal tool_result blocks.
		cRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatClaude, gReq)
		require.NoError(t, err)
		cReq := cRes.Value.(*dto.ClaudeRequest)
		cBlocks := cReq.Messages[2].Content.([]dto.ClaudeMediaMessage)
		require.Len(t, cBlocks, 1)
		require.NotNil(t, cBlocks[0].IsError)
		assert.True(t, *cBlocks[0].IsError)
		inner, ok := cBlocks[0].Content.([]dto.ClaudeMediaMessage)
		require.True(t, ok)
		require.Len(t, inner, 2)
		assert.Equal(t, "image", inner[1].Type)

		// Claude -> Responses preserves incomplete status for is_error.
		rRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatOpenAIResponses, claudeReq)
		require.NoError(t, err)
		rReq := rRes.Value.(*dto.OpenAIResponsesRequest)
		assert.Contains(t, string(rReq.Input), `"status":"incomplete"`)
	})

	t.Run("parallel tool results merge for claude and mid-conversation developer keeps order", func(t *testing.T) {
		req := &dto.GeneralOpenAIRequest{
			Model:     "claude-test",
			MaxTokens: kitutil.GetPointer(uint(100)),
			Messages: []dto.Message{
				{Role: "system", Content: "top rule"},
				{Role: "user", Content: "run two"},
				{Role: "assistant", ToolCalls: []byte(`[{"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"b","arguments":"{}"}}]`)},
				{Role: "tool", ToolCallId: "c1", Content: "r1"},
				{Role: "tool", ToolCallId: "c2", Content: "r2"},
				{Role: "developer", Content: "mid instruction"},
			},
		}
		// To Claude: parallel tool results merge into one user turn; mid developer stays after tools as user turn (not hoisted to top system).
		cRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatClaude, req)
		require.NoError(t, err)
		cReq := cRes.Value.(*dto.ClaudeRequest)
		sysBlocks := cReq.System.([]dto.ClaudeMediaMessage)
		require.Len(t, sysBlocks, 1)
		assert.Equal(t, "top rule", sysBlocks[0].GetText())
		require.Len(t, cReq.Messages, 4)
		toolBlocks := cReq.Messages[2].Content.([]dto.ClaudeMediaMessage)
		require.Len(t, toolBlocks, 2)
		assert.Equal(t, "tool_result", toolBlocks[0].Type)
		assert.Equal(t, "tool_result", toolBlocks[1].Type)
		midBlocks := cReq.Messages[3].Content.([]dto.ClaudeMediaMessage)
		assert.Equal(t, "mid instruction", midBlocks[0].GetText())

		// To Responses: mid developer stays role=developer in input.
		rRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatOpenAIResponses, req)
		require.NoError(t, err)
		rReq := rRes.Value.(*dto.OpenAIResponsesRequest)
		assert.Equal(t, `"top rule"`, string(rReq.Instructions))
		assert.Contains(t, string(rReq.Input), `"role":"developer"`)
	})

	t.Run("document text source, input_audio, file_id, refusal, and cache_control", func(t *testing.T) {
		cc := []byte(`{"type":"ephemeral"}`)
		claudeReq := &dto.ClaudeRequest{
			Model:     "claude-test",
			MaxTokens: kitutil.GetPointer(uint(100)),
			System:    []dto.ClaudeMediaMessage{{Type: "text", Text: kitutil.GetPointer("cached sys"), CacheControl: cc}},
			Messages: []dto.ClaudeMessage{{
				Role: "user",
				Content: []dto.ClaudeMediaMessage{
					{Type: "document", Title: "Notes", Source: &dto.ClaudeMessageSource{Type: "text", MediaType: "text/plain", Data: "body text"}, CacheControl: cc},
				},
			}},
		}
		// Claude -> Chat preserves document text cleanly and carries cache_control.
		chatRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatOpenAI, claudeReq)
		require.NoError(t, err)
		chatReq := chatRes.Value.(*dto.GeneralOpenAIRequest)
		require.Len(t, chatReq.Messages, 2)
		userParts := chatReq.Messages[1].ParseContent()
		require.Len(t, userParts, 1)
		assert.Equal(t, "<document title=\"Notes\">\nbody text\n</document>", userParts[0].Text)
		assert.JSONEq(t, `{"type":"ephemeral"}`, string(userParts[0].CacheControl))

		// Chat with cache_control, input_audio, file_id, and refusal -> Responses & Claude.
		refusalText := "cannot comply"
		richChat := &dto.GeneralOpenAIRequest{
			Model:     "gpt-test",
			MaxTokens: kitutil.GetPointer(uint(100)),
			Messages: []dto.Message{
				{Role: "system", Content: []dto.MediaContent{{Type: "text", Text: "sys", CacheControl: cc}}},
				{Role: "user", Content: []dto.MediaContent{
					{Type: "text", Text: "listen", CacheControl: cc},
					{Type: dto.ContentTypeInputAudio, InputAudio: &dto.MessageInputAudio{Data: "UklGRg==", Format: "wav"}},
					{Type: dto.ContentTypeFile, File: &dto.MessageFile{FileId: "file-123", FileName: "spec.pdf"}},
				}},
				{Role: "assistant", Refusal: &refusalText},
			},
		}
		respRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatOpenAIResponses, richChat)
		require.NoError(t, err)
		respWire := string(respRes.Value.(*dto.OpenAIResponsesRequest).Input)
		assert.Contains(t, respWire, `"type":"input_audio"`)
		assert.Contains(t, respWire, `"file_id":"file-123"`)
		assert.Contains(t, respWire, `"filename":"spec.pdf"`)
		assert.Contains(t, respWire, `"type":"refusal"`)
		assert.Contains(t, respWire, "cannot comply")

		claudeRes, err := ConvertRequest(nil, goldenInfo(), types.RelayFormatClaude, richChat)
		require.NoError(t, err)
		claudeOut := claudeRes.Value.(*dto.ClaudeRequest)
		claudeWire, err := kitutil.Marshal(claudeOut)
		require.NoError(t, err)
		assert.Contains(t, string(claudeWire), `"cache_control":{"type":"ephemeral"}`)
		assert.Contains(t, string(claudeWire), "cannot comply")
	})

	t.Run("sidecar recovers native server tool blocks across turns", func(t *testing.T) {
		key := func() ([]byte, error) { return bytes.Repeat([]byte{9}, 32), nil }
		info := &convmeta.Values{ChannelMetaAttached: true, UpstreamModelName: "claude-test", Options: &convmeta.Options{TurnKey: key}}

		nativeClaude := claudeStreamChunk(`{
			"type":"message",
			"role":"assistant",
			"content":[
				{"type":"server_tool_use","id":"srv_1","name":"web_search","input":{"query":"weather"}},
				{"type":"web_search_tool_result","tool_use_id":"srv_1","content":[{"type":"web_search_result","url":"https://example.com","title":"Sunny"}]},
				{"type":"text","text":"It is sunny."}
			],
			"stop_reason":"end_turn"
		}`)
		resp, err := ConvertResponse(nil, info, types.RelayFormatOpenAI, nativeClaude)
		require.NoError(t, err)
		msg := resp.Value.(*dto.OpenAITextResponse).Choices[0].Message
		require.Contains(t, string(msg.ReasoningDetails), "TkFU")

		nextReq := &dto.GeneralOpenAIRequest{
			Model:     "claude-test",
			MaxTokens: kitutil.GetPointer(uint(100)),
			Messages: []dto.Message{
				{Role: "user", Content: "weather?"},
				msg,
				{Role: "user", Content: "tomorrow?"},
			},
		}
		out, err := ConvertRequest(nil, info, types.RelayFormatClaude, nextReq)
		require.NoError(t, err)
		wire, err := kitutil.Marshal(out.Value)
		require.NoError(t, err)
		assert.NotContains(t, string(wire), "TkFU")
		assert.Contains(t, string(wire), `"type":"server_tool_use"`)
		assert.Contains(t, string(wire), `"type":"web_search_tool_result"`)
		assert.Contains(t, string(wire), "It is sunny.")
	})
}
