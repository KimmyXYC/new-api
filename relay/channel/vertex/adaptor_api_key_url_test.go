package vertex

import (
	"encoding/json"
	"net/http/httptest"
	"testing"

	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGetRequestURLWithAPIKey(t *testing.T) {
	tests := []struct {
		name      string
		projectID string
		region    string
		stream    bool
		want      string
	}{
		{
			name:      "project ID keeps the global region",
			projectID: "my-project",
			region:    `{"default":"global"}`,
			want:      "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/google/models/gemini-4-argon:generateContent?key=test-key",
		},
		{
			name:      "project ID keeps a regional endpoint when streaming",
			projectID: "my-project",
			region:    `{"default":"us-central1"}`,
			stream:    true,
			want:      "https://us-central1-aiplatform.googleapis.com/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-4-argon:streamGenerateContent?alt=sse&key=test-key",
		},
		{
			name:   "no project ID keeps the express-mode URL",
			region: `{"default":"global"}`,
			want:   "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-4-argon:generateContent?key=test-key",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			info := &relaycommon.RelayInfo{
				IsStream:        tt.stream,
				OriginModelName: "gemini-4-argon",
				ChannelMeta: &relaycommon.ChannelMeta{
					ApiVersion:        tt.region,
					ApiKey:            "test-key",
					UpstreamModelName: "gemini-4-argon",
					ChannelOtherSettings: dto.ChannelOtherSettings{
						VertexKeyType:   dto.VertexKeyTypeAPIKey,
						VertexProjectID: tt.projectID,
					},
				},
			}
			adaptor := &Adaptor{}
			adaptor.Init(info)

			got, err := adaptor.GetRequestURL(info)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestVertexAdaptorCrossProtocolRequestConversion(t *testing.T) {
	gin.SetMode(gin.TestMode)
	maxTokens := uint(128)

	t.Run("Claude request to Vertex Gemini model converts to GeminiChatRequest", func(t *testing.T) {
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		info := &relaycommon.RelayInfo{
			OriginModelName: "gemini-2.5-pro",
			ChannelMeta:     &relaycommon.ChannelMeta{UpstreamModelName: "gemini-2.5-pro"},
		}
		adaptor := &Adaptor{}
		adaptor.Init(info)
		converted, err := adaptor.ConvertClaudeRequest(c, info, &dto.ClaudeRequest{
			Model:     "gemini-2.5-pro",
			MaxTokens: &maxTokens,
			Messages:  []dto.ClaudeMessage{{Role: "user", Content: "hi"}},
		})
		require.NoError(t, err)
		geminiReq, ok := converted.(*dto.GeminiChatRequest)
		require.True(t, ok, "expected *dto.GeminiChatRequest, got %T", converted)
		require.Len(t, geminiReq.Contents, 1)
		assert.Equal(t, "hi", geminiReq.Contents[0].Parts[0].Text)
	})

	t.Run("Gemini request to Vertex Claude model converts to VertexAIClaudeRequest", func(t *testing.T) {
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		info := &relaycommon.RelayInfo{
			OriginModelName: "claude-sonnet-4-5-20250929",
			ChannelMeta:     &relaycommon.ChannelMeta{UpstreamModelName: "claude-sonnet-4-5-20250929"},
		}
		adaptor := &Adaptor{}
		adaptor.Init(info)
		converted, err := adaptor.ConvertGeminiRequest(c, info, &dto.GeminiChatRequest{
			Contents:         []dto.GeminiChatContent{{Role: "user", Parts: []dto.GeminiPart{{Text: "hello"}}}},
			GenerationConfig: dto.GeminiChatGenerationConfig{MaxOutputTokens: &maxTokens},
		})
		require.NoError(t, err)
		claudeReq, ok := converted.(*VertexAIClaudeRequest)
		require.True(t, ok, "expected *VertexAIClaudeRequest, got %T", converted)
		assert.Equal(t, anthropicVersion, claudeReq.AnthropicVersion)
		require.Len(t, claudeReq.Messages, 1)
	})

	t.Run("Responses request converts for Vertex Gemini and Claude models", func(t *testing.T) {
		c1, _ := gin.CreateTestContext(httptest.NewRecorder())
		gemInfo := &relaycommon.RelayInfo{
			OriginModelName: "gemini-2.5-pro",
			ChannelMeta:     &relaycommon.ChannelMeta{UpstreamModelName: "gemini-2.5-pro"},
		}
		gemAdaptor := &Adaptor{}
		gemAdaptor.Init(gemInfo)
		gemConverted, err := gemAdaptor.ConvertOpenAIResponsesRequest(c1, gemInfo, dto.OpenAIResponsesRequest{
			Model: "gemini-2.5-pro",
			Input: json.RawMessage(`"hello"`),
		})
		require.NoError(t, err)
		_, ok := gemConverted.(*dto.GeminiChatRequest)
		require.True(t, ok, "expected *dto.GeminiChatRequest, got %T", gemConverted)

		c2, _ := gin.CreateTestContext(httptest.NewRecorder())
		claudeInfo := &relaycommon.RelayInfo{
			OriginModelName: "claude-sonnet-4-5-20250929",
			ChannelMeta:     &relaycommon.ChannelMeta{UpstreamModelName: "claude-sonnet-4-5-20250929"},
		}
		claudeAdaptor := &Adaptor{}
		claudeAdaptor.Init(claudeInfo)
		claudeConverted, err := claudeAdaptor.ConvertOpenAIResponsesRequest(c2, claudeInfo, dto.OpenAIResponsesRequest{
			Model:           "claude-sonnet-4-5-20250929",
			Input:           json.RawMessage(`"hello"`),
			MaxOutputTokens: &maxTokens,
		})
		require.NoError(t, err)
		_, ok = claudeConverted.(*VertexAIClaudeRequest)
		require.True(t, ok, "expected *VertexAIClaudeRequest, got %T", claudeConverted)
	})
}
