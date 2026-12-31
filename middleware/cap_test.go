package middleware

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/gin-gonic/gin"
)

type capTransport func(*http.Request) (*http.Response, error)

func (f capTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestCapVerification(t *testing.T) {
	oldClient, oldMap, oldEnabled := capClient, common.OptionMap, common.TurnstileCheckEnabled
	t.Cleanup(func() {
		capClient, common.OptionMap, common.TurnstileCheckEnabled = oldClient, oldMap, oldEnabled
	})
	common.TurnstileCheckEnabled = true
	common.OptionMap = map[string]string{
		"BotProtectionProvider": "cap",
		"CapConfigSecret":       `{"endpoint":"https://cap.example.com/site","secret":"private"}`,
	}
	for _, tc := range []struct {
		name, token, body string
		status            int
		allow             bool
	}{
		{"valid", "proof", `{"success":true}`, 200, true},
		{"missing", "", `{"success":true}`, 200, false},
		{"invalid", "proof", `{"success":false}`, 200, false},
		{"malformed", "proof", "not JSON", 200, false},
		{"unavailable", "proof", `{"success":true}`, 503, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			capClient = &http.Client{Transport: capTransport(func(r *http.Request) (*http.Response, error) {
				var data map[string]string
				if r.Method != "POST" || r.URL.String() != "https://cap.example.com/site/siteverify" ||
					r.Header.Get("Content-Type") != "application/json" || common.DecodeJson(r.Body, &data) != nil ||
					data["secret"] != "private" || data["response"] != "proof" {
					t.Fatal("incorrect Cap request")
				}
				return &http.Response{StatusCode: tc.status, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			})}
			w := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(w)
			c.Request = httptest.NewRequest("POST", "/?turnstile="+tc.token, nil)
			TurnstileCheck()(c)
			if c.IsAborted() == tc.allow || strings.Contains(w.Body.String(), "private") {
				t.Fatal("unexpected Cap decision or secret disclosure")
			}
		})
	}
}

func TestCapRejectsUnsafeConfig(t *testing.T) {
	for _, endpoint := range []string{"https://127.0.0.1/site", "http://cap.example.com/site", "https://user@cap.example.com/key", "https://cap.example.com/site?secret=value", "https://cap.example.com/"} {
		body, _ := common.Marshal(common.CapConfig{Endpoint: endpoint, Secret: "private"})
		if _, ok := common.ParseCapConfig(string(body)); ok {
			t.Errorf("accepted invalid endpoint %q", endpoint)
		}
	}
}
