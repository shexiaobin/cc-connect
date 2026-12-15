package feishu

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"mime"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/chenhg5/cc-connect/core"
	larkim "github.com/larksuite/oapi-sdk-go/v3/service/im/v1"
)

// A direct chat already addresses the bot. In groups retain the explicit
// mention gate even when group_reply_all admits ordinary chatter.
func (p *Platform) filterQuotedFilesForUser(metas []quotedFileMeta, mentions []*larkim.MentionEvent, userID string, rc replyContext) []quotedFileMeta {
	if len(metas) == 0 || userID == "" {
		return nil
	}
	if !rc.privateChat {
		bot := p.getBotOpenID()
		if bot == "" || !isBotMentioned(mentions, bot) {
			return nil
		}
	}
	var kept []quotedFileMeta
	for _, m := range metas {
		if m.chatID != "" && m.chatID != rc.chatID {
			continue
		}
		ownUpload := m.senderID == userID && (m.senderType == "user" || m.senderType == "")
		ownBot := m.senderType == "app" && p.appID != "" && m.senderID == p.appID && m.chatID != ""
		if ownUpload || ownBot {
			kept = append(kept, m)
		}
	}
	return kept
}

type resourceError struct {
	code int
	err  error
}

func (e *resourceError) Error() string { return e.err.Error() }

// Only attach failure details to authorized files. Raw SDK errors can
// contain access tokens and resource URLs, so use stable diagnostic codes.
func (p *Platform) resolveQuotedFiles(ctx context.Context, q *quotedMessage, mentions []*larkim.MentionEvent, userID string, rc replyContext, text string) []core.FileAttachment {
	var out []core.FileAttachment
	for _, m := range p.filterQuotedFilesForUser(q.files, mentions, userID, rc) {
		if p.isMessageRecalled(m.messageID) {
			continue
		}
		name := strings.TrimSpace(strings.NewReplacer("\r", " ", "\n", " ").Replace(m.fileName))
		if name == "" {
			name = "attachment"
		}
		var data []byte
		var err error
		reason := "missing_file_key"
		if m.fileKey != "" && m.messageID != "" {
			if m.senderType == "app" {
				data = p.sentReports.get(m.chatID, m.fileKey)
			}
			if data == nil {
				downloadCtx, cancel := context.WithTimeout(ctx, 45*time.Second)
				data, err = p.downloadResourceContext(downloadCtx, m.messageID, m.fileKey, "file")
				cancel()
				if err == nil && m.senderType == "app" {
					p.sentReports.put(m.chatID, m.fileKey, data)
				}
			}
			reason = "empty_resource"
			if err != nil {
				reason = "download_failed"
				var api *resourceError
				if errors.As(err, &api) {
					reason = fmt.Sprintf("Feishu %d", api.code)
				} else if errors.Is(err, context.DeadlineExceeded) {
					reason = "timeout"
				}
			}
		}
		if err != nil || len(data) == 0 {
			notice := core.NewI18n(core.DetectLanguage(text)).Tf(core.MsgAttachmentUnavailable, name)
			q.text += "\n" + notice + " [" + reason + "]"
			slog.Warn(p.tag()+": quoted attachment unavailable", "reason", reason)
			continue
		}
		mt := mime.TypeByExtension(strings.ToLower(filepath.Ext(name)))
		if mt == "" {
			mt = http.DetectContentType(data)
		}
		q.text += fmt.Sprintf("\n[attachment %q]", name)
		out = append(out, core.FileAttachment{FileName: name, MimeType: mt, Data: data})
	}
	if len(out) > 0 {
		slog.Info(p.tag()+": resolved quoted files", "count", len(out))
	}
	return out
}

// Per-Platform cache of immutable snapshots. Never match by display name or
// scan an agent's workspace. Access always requires fresh parent metadata.
type reportCache struct {
	mu      sync.Mutex
	entries []reportSnapshot
}
type reportSnapshot struct {
	chat, key string
	expires   time.Time
	data      []byte
}

const reportCacheBytes = 8 << 20

func (c *reportCache) put(chat, key string, data []byte) {
	if chat == "" || key == "" || len(data) == 0 || len(data) > reportCacheBytes {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	now := time.Now()
	entries := []reportSnapshot{{chat, key, now.Add(24 * time.Hour), bytes.Clone(data)}}
	size := len(data)
	for _, e := range c.entries {
		if (chat == e.chat && key == e.key) || !e.expires.After(now) {
			continue
		}
		if len(entries) >= 16 || size+len(e.data) > reportCacheBytes {
			break
		}
		entries = append(entries, e)
		size += len(e.data)
	}
	c.entries = entries
}
func (c *reportCache) get(chat, key string) []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, e := range c.entries {
		if e.chat == chat && e.key == key && time.Now().Before(e.expires) {
			return bytes.Clone(e.data)
		}
	}
	return nil
}
