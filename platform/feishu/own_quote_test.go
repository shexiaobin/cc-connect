package feishu

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
	lark "github.com/larksuite/oapi-sdk-go/v3"
	larkim "github.com/larksuite/oapi-sdk-go/v3/service/im/v1"
)

func TestQuoteBotReport(t *testing.T) {
	for _, tc := range []struct {
		name, chat, sender, kind, typ string
		mention, want, failure        bool
	}{
		{"direct bot report", "oc_current", "cli_own", "app", "p2p", false, true, false},
		{"direct own upload", "oc_current", "ou_me", "user", "p2p", false, true, false},
		{"direct foreign user", "oc_current", "ou_other", "user", "p2p", false, false, false},
		{"foreign bot", "oc_current", "cli_other", "app", "p2p", false, false, false},
		{"cross chat", "oc_else", "cli_own", "app", "p2p", false, false, false},
		{"missing chat", "", "cli_own", "app", "p2p", false, false, false},
		{"wrong sender type", "oc_current", "cli_own", "user", "p2p", false, false, false},
		{"group mention", "oc_current", "cli_own", "app", "group", true, true, false},
		{"group chatter", "oc_current", "cli_own", "app", "group", false, false, false},
		{"download failure", "oc_current", "cli_own", "app", "p2p", false, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var downloads atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				switch r.URL.Path {
				case "/open-apis/auth/v3/tenant_access_token/internal":
					writeJSON(t, w, map[string]any{"code": 0, "tenant_access_token": "mock", "expire": 7200})
				case "/open-apis/im/v1/messages/om_parent":
					item := map[string]any{"chat_id": tc.chat, "msg_type": "file", "sender": map[string]string{"id": tc.sender, "sender_type": tc.kind}, "body": map[string]string{"content": "{\"file_key\":\"file_x\",\"file_name\":\"report.xlsx\"}"}}
					writeJSON(t, w, map[string]any{"code": 0, "data": map[string]any{"items": []any{item}}})
				case "/open-apis/im/v1/messages/om_parent/resources/file_x":
					downloads.Add(1)
					if tc.failure {
						w.WriteHeader(http.StatusBadRequest)
						writeJSON(t, w, map[string]any{"code": 234001, "msg": "mock failure"})
						return
					}
					w.Header().Set("Content-Type", "application/octet-stream")
					w.Write([]byte("report data"))
				default:
					t.Errorf("unexpected path %q", r.URL.Path)
				}
			}))
			defer srv.Close()
			ch := make(chan *core.Message, 1)
			p := &Platform{appID: "cli_own", botOpenID: "ou_bot", groupReplyAll: true, platformName: "feishu", dedup: &core.MessageDedup{}, client: lark.NewClient("cli_own", "mock", lark.WithOpenBaseUrl(srv.URL), lark.WithHttpClient(srv.Client())), handler: func(_ core.Platform, m *core.Message) { ch <- m }}
			p.chatNameCache.Store("oc_current", "test")
			p.userNameCache.Store("ou_me", "Me")
			p.userNameCache.Store(tc.sender, "Sender")
			msg := &larkim.EventMessage{MessageId: strPtr("om_now"), ChatId: strPtr("oc_current"), ChatType: &tc.typ, MessageType: strPtr("text"), ParentId: strPtr("om_parent"), Content: strPtr("{\"text\":\"看看报表\"}")}
			if tc.mention {
				msg.Mentions = []*larkim.MentionEvent{{Id: &larkim.UserId{OpenId: strPtr("ou_bot")}, Key: strPtr("@bot")}}
			}
			if err := p.onMessage(context.Background(), &larkim.P2MessageReceiveV1{Event: &larkim.P2MessageReceiveV1Data{Sender: &larkim.EventSender{SenderId: &larkim.UserId{OpenId: strPtr("ou_me")}}, Message: msg}}); err != nil {
				t.Fatal(err)
			}
			select {
			case got := <-ch:
				if tc.failure && !strings.Contains(got.ExtraContent, "234001") {
					t.Fatal("missing safe Feishu error code")
				}
				if (downloads.Load() != 0) != tc.want {
					t.Fatalf("downloads=%d want download=%t", downloads.Load(), tc.want)
				}
				if tc.want && !tc.failure {
					if !strings.Contains(got.ExtraContent, "report.xlsx") || len(got.Files) != 1 || string(got.Files[0].Data) != "report data" || got.Files[0].FileName != "report.xlsx" || got.Files[0].MimeType == "image/png" {
						t.Fatal("missing or invalid spreadsheet")
					}
				} else if len(got.Files) != 0 || strings.Contains(got.ExtraContent, "report.xlsx") != tc.failure {
					t.Fatalf("invalid file or notice %q", got.ExtraContent)
				}
			case <-time.After(3 * time.Second):
				t.Fatal("no dispatch")
			}
		})
	}
}

func TestReportCacheScope(t *testing.T) {
	var p Platform
	p.appID = "cli_own"
	data := []byte("first")
	p.sentReports.put("chat", "key", data)
	data[0] = 'x'
	current := replyContext{chatID: "chat", privateChat: true}
	m := quotedFileMeta{fileName: "report.pdf", chatID: "chat", fileKey: "key", messageID: "msg", senderID: "cli_own", senderType: "app"}
	q := quotedMessage{files: []quotedFileMeta{m}}
	got := p.resolveQuotedFiles(context.Background(), &q, nil, "ou_me", current, "")
	if len(got) != 1 || string(got[0].Data) != "first" {
		t.Fatal("missing snapshot")
	}
	got[0].Data[0] = 'x'
	if string(p.sentReports.get("chat", "key")) != "first" || p.sentReports.get("other", "key") != nil || p.sentReports.get("chat", "other") != nil {
		t.Fatal("mutable or unscoped cache")
	}
	q.files[0].senderID = "cli_other"
	if len(p.resolveQuotedFiles(context.Background(), &q, nil, "ou_me", current, "")) != 0 {
		t.Fatal("access checks must precede cache")
	}
	p.sentReports.entries[0].expires = time.Now().Add(-time.Minute)
	if p.sentReports.get("chat", "key") != nil {
		t.Fatal("expired cache entry")
	}
}
