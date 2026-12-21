package translation

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/convmeta"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/fxamacker/cbor/v2"
)

// The prefix is base64("NAT"). A recognized envelope is never forwarded as a
// provider signature, even when the signing key is unavailable.
const prefix = "TkFU"
const maxToken = 128 << 10

func gateway(s string) bool { return strings.HasPrefix(s, prefix) }

type reference struct {
	_                   struct{} `cbor:",toarray"`
	Kind, ID, Signature string
	Size                int
	Raw                 []byte
}
type envelope struct {
	_               struct{} `cbor:",toarray"`
	Version         int
	Protocol, Model string
	Digest          [32]byte
	Layout          []reference
}

var decoder = func() cbor.DecMode {
	d, e := (cbor.DecOptions{MaxNestedLevels: 6, MaxArrayElements: 256, MaxMapPairs: 16, IndefLength: cbor.IndefLengthForbidden, TagsMd: cbor.TagsForbidden}).DecMode()
	if e != nil {
		panic(e)
	}
	return d
}()

// Canonical CBOR keeps JSON object key order out of the message binding.
var canonical = func() cbor.EncMode {
	e, err := cbor.CanonicalEncOptions().EncMode()
	if err != nil {
		panic(err)
	}
	return e
}()

func (t turn) digest() ([32]byte, bool) {
	fields := []any{t.text("text"), t.text("thinking")}
	if ref := t.text("refusal"); ref != "" {
		fields = append(fields, ref)
	}
	for _, p := range t.parts {
		switch p.kind {
		case "call":
			fields = append(fields, []any{p.id, p.name, p.args})
		case "media":
			fields = append(fields, p.media, p.file)
		}
	}
	b, err := canonical.Marshal(fields)
	return sha256.Sum256(b), err == nil
}

func seal(info convmeta.Meta, protocol types.RelayFormat, native, visible turn) string {
	model := convmeta.UpstreamModelName(info)
	if model == "" || len(native.parts) > 256 || convmeta.OptionsOf(info).TurnKey == nil {
		return ""
	}
	e := envelope{Version: 1, Protocol: string(protocol), Model: model}
	needed := false
	size := 0
	for _, p := range native.parts {
		size += len(p.signature) + len(p.id) + len(p.raw)
		if size > maxToken || gateway(p.signature) {
			return ""
		}
		needed = needed || p.signature != "" || p.kind == "call" || p.kind == "native_block"
		e.Layout = append(e.Layout, reference{Kind: p.kind, Size: len(p.text), Signature: p.signature, ID: p.id, Raw: p.raw})
	}
	if !needed {
		return ""
	}
	var ok bool
	if e.Digest, ok = visible.digest(); !ok {
		return ""
	}
	b, err := canonical.Marshal(e)
	if err != nil || base64.StdEncoding.EncodedLen(len(b)+sha256.Size)+len(prefix) > maxToken {
		return ""
	}
	key, err := convmeta.OptionsOf(info).TurnKey()
	if err != nil || len(key) != 32 {
		return ""
	}
	mac := hmac.New(sha256.New, key)
	mac.Write(b)
	return prefix + base64.StdEncoding.EncodeToString(append(mac.Sum(nil), b...))
}
func (t turn) recover(info convmeta.Meta, target types.RelayFormat) ([]part, bool) {
	if t.role != "assistant" || !gateway(t.token) || len(t.token) > maxToken || convmeta.OptionsOf(info).TurnKey == nil {
		return nil, false
	}
	b, err := base64.StdEncoding.Strict().DecodeString(t.token[len(prefix):])
	if err != nil || len(b) <= sha256.Size {
		return nil, false
	}
	key, err := convmeta.OptionsOf(info).TurnKey()
	if err != nil || len(key) != 32 {
		return nil, false
	}
	body := b[sha256.Size:]
	mac := hmac.New(sha256.New, key)
	mac.Write(body)
	if !hmac.Equal(mac.Sum(nil), b[:sha256.Size]) {
		return nil, false
	}
	var e envelope
	if decoder.Unmarshal(body, &e) != nil || e.Version != 1 || e.Protocol != string(target) || e.Model != convmeta.UpstreamModelName(info) {
		return nil, false
	}
	if digest, ok := t.digest(); !ok || digest != e.Digest {
		return nil, false
	}
	remaining := map[string]string{"text": t.text("text"), "thinking": t.text("thinking"), "refusal": t.text("refusal")}
	var calls, media []part
	for _, p := range t.parts {
		switch p.kind {
		case "call":
			calls = append(calls, p)
		case "media":
			media = append(media, p)
		}
	}
	var parts []part
	for _, r := range e.Layout {
		p := part{kind: r.Kind, id: r.ID, signature: r.Signature}
		switch r.Kind {
		case "text", "thinking", "refusal":
			s := remaining[r.Kind]
			if r.Size < 0 || r.Size > len(s) {
				return nil, false
			}
			p.text, remaining[r.Kind] = s[:r.Size], s[r.Size:]
		case "call":
			if len(calls) == 0 {
				return nil, false
			}
			p.args, p.name = calls[0].args, calls[0].name
			calls = calls[1:]
		case "media":
			if len(media) == 0 {
				return nil, false
			}
			p.file, p.media = media[0].file, media[0].media
			media = media[1:]
		case "encrypted", "redacted_thinking":
		case "native_block":
			if len(r.Raw) == 0 {
				return nil, false
			}
			p.raw = r.Raw
		default:
			return nil, false
		}
		parts = append(parts, p)
	}
	if len(calls)+len(media)+len(remaining["thinking"])+len(remaining["text"])+len(remaining["refusal"]) != 0 {
		return nil, false
	}
	return parts, true
}

func details(token string) []byte {
	return raw([]map[string]string{{"type": "reasoning.encrypted", "data": token}})
}
func nativeTurns(v any) []turn {
	var turns []turn
	switch r := v.(type) {
	case *dto.OpenAITextResponse:
		for _, c := range r.Choices {
			t := turn{role: "assistant"}
			t.chat(c.Message)
			turns = append(turns, t)
		}
	case *dto.ClaudeResponse:
		t := turn{role: "assistant"}
		t.claudeWithNative(r.Content, true)
		turns = append(turns, t)
	case *dto.GeminiChatResponse:
		for _, c := range r.Candidates {
			t := turn{role: "assistant"}
			t.gemini(c.Content.Parts)
			turns = append(turns, t)
		}
	case *dto.OpenAIResponsesResponse:
		t := turn{role: "assistant"}
		for _, o := range r.Output {
			t.responseWithNative(o, true)
		}
		turns = append(turns, t)
	}
	return turns
}
func Attach(info convmeta.Meta, from types.RelayFormat, in, out any) {
	if convmeta.OptionsOf(info).TurnKey == nil {
		return
	}
	native := nativeTurns(in)
	for i, t := range nativeTurns(out) {
		if i >= len(native) {
			break
		}
		token := seal(info, from, native[i], t)
		if token == "" {
			continue
		}
		switch r := out.(type) {
		case *dto.OpenAITextResponse:
			r.Choices[i].Message.ReasoningDetails = details(token)
		case *dto.OpenAIResponsesResponse:
			r.Output = append([]dto.ResponsesOutput{{Type: "reasoning", ID: "rs_" + kitutil.GetUUID(), EncryptedContent: token}}, r.Output...)
		case *dto.ClaudeResponse:
			r.Content = append(r.Content, dto.ClaudeMediaMessage{Type: "redacted_thinking", Data: token})
		case *dto.GeminiChatResponse:
			c := &r.Candidates[i].Content
			if len(c.Parts) > 0 {
				c.Parts[len(c.Parts)-1].ThoughtSignature = raw(token)
			}
		}
	}
}
