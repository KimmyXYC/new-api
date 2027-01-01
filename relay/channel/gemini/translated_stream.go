package gemini

import (
	"github.com/QuantumNous/new-api/common"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relay/helper"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/QuantumNous/new-api/service"
	"github.com/gin-gonic/gin"
	"net/http"
)

// Keep the native scanner responsible for accounting and disconnects.
func translatedStream(c *gin.Context, info *relaycommon.RelayInfo, resp *http.Response) (*dto.Usage, *types.NewAPIError) {
	state, err := relayconvert.NewResponseStreamState(types.RelayFormatGemini, info.RelayFormat, relayconvert.ResponseStreamOptions{ID: helper.GetResponseID(c), Created: common.GetTimestamp(), Model: info.UpstreamModelName, IncludeUsage: info.ShouldIncludeUsage})
	if err != nil {
		return nil, types.NewError(err, types.ErrorCodeBadResponseBody)
	}
	send := func(results []relayconvert.ResponseResult) error {
		for _, r := range results {
			var err error
			switch v := r.Value.(type) {
			case *dto.ClaudeResponse:
				err = helper.ClaudeData(c, *v)
			case *dto.ChatCompletionsStreamResponse:
				// Chat clients opt in to a single, separate usage chunk.
				if len(v.Choices) > 0 {
					v.Usage = nil
				}
				err = handleStream(c, info, v)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}
	var convertErr error
	usage, apiErr := geminiStreamHandler(c, info, resp, func(_ string, v *dto.GeminiChatResponse) bool {
		results, e := service.ConvertStreamResponseChunk(c, info, state, v)
		if e != nil {
			convertErr = e
			return false
		}
		convertErr = send(results)
		return convertErr == nil
	})
	if convertErr != nil {
		return usage, types.NewError(convertErr, types.ErrorCodeBadResponseBody)
	}
	if apiErr != nil || isGeminiDownstreamStop(c, info) {
		return usage, apiErr
	}
	state.SetUsage(usage)
	results, e := service.FinalizeStreamResponse(c, info, state)
	if e == nil {
		e = send(results)
	}
	if e != nil {
		return usage, types.NewError(e, types.ErrorCodeBadResponseBody)
	}
	if info.RelayFormat == types.RelayFormatOpenAI {
		helper.Done(c)
	}
	return usage, nil
}
