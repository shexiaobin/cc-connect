package antigravity

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

// antigravitySession manages multi-turn conversations with the Antigravity CLI (agy).
type antigravitySession struct {
	cmd              string
	extraArgs        []string // extra args from cmd, prepended before agy args
	workDir          string
	model            string
	mode             string
	timeout          time.Duration
	extraEnv         []string
	events           chan core.Event
	closeOnce        sync.Once
	chatID           atomic.Value // stores string
	ctx              context.Context
	cancel           context.CancelFunc
	wg               sync.WaitGroup
	alive            atomic.Bool
	permissionBridge *agyPermissionBridge
}

func newAntigravitySession(ctx context.Context, cmd string, extraArgs []string, workDir, model, mode, resumeID string, extraEnv []string, timeout time.Duration) (*antigravitySession, error) {
	sessionCtx, cancel := context.WithCancel(ctx)

	as := &antigravitySession{
		cmd:       cmd,
		extraArgs: extraArgs,
		workDir:   workDir,
		model:     model,
		mode:      mode,
		timeout:   timeout,
		extraEnv:  extraEnv,
		events:    make(chan core.Event, 64),
		ctx:       sessionCtx,
		cancel:    cancel,
	}
	as.alive.Store(true)

	if mode == "default" {
		bridge, err := newAgyPermissionBridge(sessionCtx, as.events)
		if err != nil {
			cancel()
			return nil, fmt.Errorf("antigravity: initialize permission bridge: %w", err)
		}
		as.permissionBridge = bridge
	}

	if resumeID != "" && resumeID != core.ContinueSession {
		as.chatID.Store(resumeID)
	}

	return as, nil
}

func (as *antigravitySession) Send(prompt string, messageID string, images []core.ImageAttachment, files []core.FileAttachment) error {
	if !as.alive.Load() {
		return fmt.Errorf("session is closed")
	}

	// Capture existing chat logs/conversation DBs so we can identify a new
	// session on first turn even when stream-json output is unavailable.
	preEntries := snapshotAntigravitySessions(as.workDir)

	// Save images and files into the workspace
	attachDir := filepath.Join(as.workDir, ".cc-connect", "attachments")
	if (len(images) > 0 || len(files) > 0) && os.MkdirAll(attachDir, 0o755) != nil {
		attachDir = os.TempDir()
	}

	var imageRefs []string
	for i, img := range images {
		ext := ".png"
		switch img.MimeType {
		case "image/jpeg":
			ext = ".jpg"
		case "image/gif":
			ext = ".gif"
		case "image/webp":
			ext = ".webp"
		}
		fname := fmt.Sprintf("img_%d_%d%s", time.Now().UnixMilli(), i, ext)
		fpath := filepath.Join(attachDir, fname)
		if err := os.WriteFile(fpath, img.Data, 0o600); err == nil {
			imageRefs = append(imageRefs, fpath)
		}
	}

	var fileRefs []string
	for i, f := range files {
		fname := filepath.Base(f.FileName)
		if fname == "" || fname == "." || fname == ".." {
			fname = fmt.Sprintf("file_%d_%d", time.Now().UnixMilli(), i)
		}
		fpath := filepath.Join(attachDir, fname)
		if err := os.WriteFile(fpath, f.Data, 0o600); err == nil {
			fileRefs = append(fileRefs, fpath)
		}
	}

	chatID := as.CurrentSessionID()
	isResume := chatID != ""

	// Attach image and file references to prompt
	fullPrompt := prompt
	if len(imageRefs) > 0 {
		if fullPrompt == "" {
			fullPrompt = "Please analyze the attached image(s)."
		}
		fullPrompt += "\n\n[Attached images saved at: " + strings.Join(imageRefs, ", ") + "]"
	}
	if len(fileRefs) > 0 {
		if fullPrompt == "" {
			fullPrompt = "Please analyze the attached file(s)."
		}
		fullPrompt += "\n\n[Attached files saved at: " + strings.Join(fileRefs, ", ") + "]"
	}
	agyConfigDir := ""
	if as.permissionBridge != nil {
		agyConfigDir = as.permissionBridge.AgyConfigDir()
	}
	args := as.buildAntigravityArgs(chatID, isResume, as.mode, agyConfigDir, fullPrompt)
	if strings.TrimSpace(as.model) != "" {
		slog.Warn("antigravitySession: model is configured but ignored because agy does not support --model yet", "model", as.model)
	}

	var ctx context.Context
	var cancel context.CancelFunc
	if as.timeout > 0 {
		ctx, cancel = context.WithTimeout(as.ctx, as.timeout)
	} else {
		ctx, cancel = context.WithCancel(as.ctx)
	}

	started := false
	defer func() {
		if !started {
			cancel()
		}
	}()

	slog.Debug("antigravitySession: launching", "resume", isResume, "args", core.RedactArgs(args))
	cmd := exec.CommandContext(ctx, as.cmd, args...)
	cmd.WaitDelay = 1 * time.Second
	cmd.Dir = as.workDir
	env := os.Environ()
	if len(as.extraEnv) > 0 {
		env = core.MergeEnv(env, as.extraEnv)
	}
	if as.permissionBridge != nil {
		env = core.MergeEnv(env, as.permissionBridge.Env())
	}
	cmd.Env = env

	// Keep stdin disconnected: agy --print consumes piped stdin to EOF before
	// processing the prompt, so an open pipe would deadlock the turn.
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("antigravitySession: stdout pipe: %w", err)
	}

	var stderrBuf bytes.Buffer
	cmd.Stderr = &stderrBuf

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("antigravitySession: start: %w", err)
	}

	started = true
	as.wg.Add(1)
	go func() {
		defer cancel()
		as.readLoop(ctx, cmd, stdout, &stderrBuf, append(imageRefs, fileRefs...), preEntries, time.Now())
	}()

	return nil
}

func (as *antigravitySession) buildAntigravityArgs(chatID string, isResume bool, mode, agyConfigDir, fullPrompt string) []string {
	// Prepend extra args from cmd so wrappers like "timeout 3600 agy" work.
	// Keep "-p <prompt>" at the very end because agy consumes the immediate next arg.
	args := append([]string{}, as.extraArgs...)
	if agyConfigDir != "" {
		// Antigravity currently names this compatibility flag --gemini_dir.
		args = append(args, "--gemini_dir="+agyConfigDir, "--print-timeout=24h")
	}
	if !hasOutputFormatFlag(as.extraArgs) {
		args = append(args, "--output-format", "stream-json")
	}
	if isResume {
		args = append(args, "--conversation", chatID)
	}
	switch mode {
	case "yolo":
		args = append(args, "--dangerously-skip-permissions")
	case "plan":
		args = append(args, "--sandbox")
	}
	args = append(args, "-p", fullPrompt)
	return args
}

func hasOutputFormatFlag(args []string) bool {
	for _, arg := range args {
		if arg == "--output-format" || strings.HasPrefix(arg, "--output-format=") {
			return true
		}
	}
	return false
}

type agyUsage struct {
	InputTokens     int `json:"input_tokens"`
	OutputTokens    int `json:"output_tokens"`
	ThinkingTokens  int `json:"thinking_tokens"`
	CacheReadTokens int `json:"cache_read_tokens"`
	TotalTokens     int `json:"total_tokens"`
}

type agyToolInfo struct {
	Name       string         `json:"name"`
	Parameters map[string]any `json:"parameters"`
	Output     string         `json:"output"`
	Error      string         `json:"error"`
}

type agyStepUpdate struct {
	ConversationID string       `json:"conversation_id"`
	StepIndex      int          `json:"step_index"`
	State          string       `json:"state"`
	StepType       string       `json:"step_type"`
	TextDelta      string       `json:"text_delta"`
	ThinkingDelta  string       `json:"thinking_delta"`
	ToolName       string       `json:"tool_name"`
	ToolInfo       *agyToolInfo `json:"tool_info"`
	Usage          *agyUsage    `json:"usage"`
}

type agyResultPayload struct {
	ConversationID string    `json:"conversation_id"`
	Status         string    `json:"status"`
	Response       string    `json:"response"`
	Error          string    `json:"error"`
	Usage          *agyUsage `json:"usage"`
}

type agyStreamEvent struct {
	Event          string            `json:"event"`
	ConversationID string            `json:"conversation_id"`
	StepUpdate     *agyStepUpdate    `json:"step_update"`
	Result         *agyResultPayload `json:"result"`
}

func (as *antigravitySession) recordSessionID(sid string) {
	sid = strings.TrimSpace(sid)
	if sid == "" || as.CurrentSessionID() == sid {
		return
	}
	as.chatID.Store(sid)
	slog.Debug("antigravitySession: recorded session ID", "session_id", sid)
	select {
	case as.events <- core.Event{Type: core.EventText, SessionID: sid}:
	case <-as.ctx.Done():
	}
}

type agyProgressStep struct {
	Title  string `json:"title"`
	Status string `json:"status"`
}

type agyTurnState struct {
	sawStreamJSON     bool
	streamedText      bool
	textSinceLastTool bool
	finalResult       *agyResultPayload
	seenToolStart     map[int]bool
	seenToolDone      map[int]bool
	prevStepStatus    map[string]string
	lastStepSummary   string
}

func newAgyTurnState() *agyTurnState {
	return &agyTurnState{
		seenToolStart:  make(map[int]bool),
		seenToolDone:   make(map[int]bool),
		prevStepStatus: make(map[string]string),
	}
}

func parseUpdateStepsParam(params map[string]any) []agyProgressStep {
	if len(params) == 0 {
		return nil
	}
	rawSteps, ok := params["steps"]
	if !ok || rawSteps == nil {
		return nil
	}

	var parsed []agyProgressStep
	switch v := rawSteps.(type) {
	case string:
		if err := json.Unmarshal([]byte(v), &parsed); err != nil {
			return nil
		}
	case []any:
		parsed = make([]agyProgressStep, 0, len(v))
		for _, item := range v {
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			title, _ := m["title"].(string)
			status, _ := m["status"].(string)
			parsed = append(parsed, agyProgressStep{Title: title, Status: status})
		}
	default:
		return nil
	}

	steps := make([]agyProgressStep, 0, len(parsed))
	for _, s := range parsed {
		title := strings.TrimSpace(s.Title)
		if title == "" {
			continue
		}
		steps = append(steps, agyProgressStep{
			Title:  title,
			Status: strings.ToLower(strings.TrimSpace(s.Status)),
		})
	}
	return steps
}

func formatUpdateStepsProgress(steps []agyProgressStep, prev map[string]string) string {
	total := len(steps)
	var (
		doneCount          int
		newlyDone          []string
		newlyFailed        []string
		inProgress         []string
		hasActiveOrPending bool
	)

	current := make(map[string]string, total)
	for _, s := range steps {
		title := strings.TrimSpace(s.Title)
		if title == "" {
			continue
		}
		status := strings.ToLower(strings.TrimSpace(s.Status))
		prevStatus := ""
		if prev != nil {
			prevStatus = prev[title]
		}
		current[title] = status

		switch status {
		case "done":
			doneCount++
			if prevStatus != "done" {
				newlyDone = append(newlyDone, title)
			}
		case "in_progress":
			inProgress = append(inProgress, title)
			hasActiveOrPending = true
		case "pending":
			hasActiveOrPending = true
		case "failed":
			if prevStatus != "failed" {
				newlyFailed = append(newlyFailed, title)
			}
		}
	}

	if prev != nil {
		for k := range prev {
			if _, ok := current[k]; !ok {
				delete(prev, k)
			}
		}
		for k, v := range current {
			prev[k] = v
		}
	}

	if total == 0 || (!hasActiveOrPending && len(newlyFailed) == 0) {
		return ""
	}
	if len(newlyDone) == 0 && len(newlyFailed) == 0 && len(inProgress) == 0 {
		return ""
	}

	lines := []string{fmt.Sprintf("📋 进度（%d/%d）", doneCount, total)}
	if len(newlyDone) > 0 {
		lines = append(lines, "✅ 已完成："+strings.Join(newlyDone, "、"))
	}
	if len(newlyFailed) > 0 {
		lines = append(lines, "❌ 失败："+strings.Join(newlyFailed, "、"))
	}
	if len(inProgress) > 0 {
		lines = append(lines, "🔄 进行中："+strings.Join(inProgress, "、"))
	}
	return strings.Join(lines, "\n")
}

func (as *antigravitySession) readLoop(ctx context.Context, cmd *exec.Cmd, stdout io.ReadCloser, stderrBuf *bytes.Buffer, tempFiles []string, preEntries map[string]bool, sendStartedAt time.Time) {
	defer as.wg.Done()

	st := newAgyTurnState()

	defer func() {
		for _, f := range tempFiles {
			_ = os.Remove(f)
		}

		err := cmd.Wait()

		// Detect conversation ID if this was the first turn of a fresh session
		// and stream-json did not already report it.
		if as.CurrentSessionID() == "" {
			var sid string
			for attempt := 0; attempt < 15; attempt++ {
				sid = as.detectNewSessionID(preEntries, sendStartedAt)
				if sid != "" {
					break
				}
				time.Sleep(20 * time.Millisecond)
			}
			if sid != "" {
				as.recordSessionID(sid)
			}
		}

		sid := as.CurrentSessionID()
		var resultErr error
		if st.finalResult != nil && (strings.EqualFold(st.finalResult.Status, "ERROR") || strings.TrimSpace(st.finalResult.Error) != "") {
			errMsg := strings.TrimSpace(st.finalResult.Error)
			if errMsg == "" {
				errMsg = "antigravity turn failed"
			}
			resultErr = fmt.Errorf("%s", errMsg)
		}

		if err != nil {
			stderrMsg := strings.TrimSpace(stderrBuf.String())
			if stderrMsg != "" {
				slog.Error("antigravitySession: process failed", "error", err, "stderr", stderrMsg)
				if resultErr == nil {
					resultErr = fmt.Errorf("%s", stderrMsg)
				}
				select {
				case as.events <- core.Event{Type: core.EventError, Error: fmt.Errorf("%s", stderrMsg)}:
				case <-as.ctx.Done():
				}
			} else if resultErr != nil {
				slog.Error("antigravitySession: turn failed", "error", resultErr)
				select {
				case as.events <- core.Event{Type: core.EventError, Error: resultErr}:
				case <-as.ctx.Done():
				}
			}
		} else if resultErr != nil {
			slog.Error("antigravitySession: result error", "error", resultErr)
			select {
			case as.events <- core.Event{Type: core.EventError, Error: resultErr}:
			case <-as.ctx.Done():
			}
		}

		// Ensure the final response text is surfaced if tools ran and no trailing
		// agent_response text delta was emitted before result.
		if st.sawStreamJSON && !st.textSinceLastTool && len(st.seenToolStart) > 0 && st.finalResult != nil && strings.TrimSpace(st.finalResult.Response) != "" {
			select {
			case as.events <- core.Event{Type: core.EventText, Content: st.finalResult.Response}:
			case <-as.ctx.Done():
			}
		}

		resEvt := core.Event{
			Type:      core.EventResult,
			SessionID: sid,
			Done:      true,
			Error:     resultErr,
		}
		if st.finalResult != nil {
			if st.finalResult.Response != "" {
				resEvt.Content = st.finalResult.Response
			}
			if st.finalResult.Usage != nil {
				resEvt.InputTokens = st.finalResult.Usage.InputTokens
				resEvt.OutputTokens = st.finalResult.Usage.OutputTokens
				resEvt.CacheReadInputTokens = st.finalResult.Usage.CacheReadTokens
			}
		} else if !st.streamedText && resultErr != nil {
			resEvt.Content = resultErr.Error()
		}

		// Finalize turn.
		select {
		case as.events <- resEvt:
		case <-as.ctx.Done():
		}
	}()

	go func() {
		<-ctx.Done()
		_ = stdout.Close()
	}()

	reader := bufio.NewReader(stdout)
	for {
		line, err := reader.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimSpace(line)
			if trimmed != "" && strings.HasPrefix(trimmed, "{") {
				var ev agyStreamEvent
				if json.Unmarshal([]byte(trimmed), &ev) == nil && isKnownAgyStreamEvent(ev.Event) {
					st.sawStreamJSON = true
					as.handleStreamEvent(&ev, st)
					if err != nil {
						if err != io.EOF && !strings.Contains(err.Error(), "file already closed") {
							slog.Error("antigravitySession: read error", "error", err)
							select {
							case as.events <- core.Event{Type: core.EventError, Error: fmt.Errorf("read stdout: %w", err)}:
							case <-as.ctx.Done():
							}
						}
						return
					}
					continue
				}
			}

			// Fallback for plain-text output (legacy agy or mock test scripts).
			if !st.sawStreamJSON {
				select {
				case as.events <- core.Event{Type: core.EventText, Content: line}:
				case <-as.ctx.Done():
					return
				}
			}
		}
		if err != nil {
			if err != io.EOF && !strings.Contains(err.Error(), "file already closed") {
				slog.Error("antigravitySession: read error", "error", err)
				select {
				case as.events <- core.Event{Type: core.EventError, Error: fmt.Errorf("read stdout: %w", err)}:
				case <-as.ctx.Done():
				}
			}
			return
		}
	}
}

func isKnownAgyStreamEvent(eventType string) bool {
	switch eventType {
	case "init", "step_update", "result", "error":
		return true
	default:
		return false
	}
}

func (as *antigravitySession) emitUpdateStepsProgress(st *agyTurnState, toolInfo *agyToolInfo) bool {
	if toolInfo == nil {
		return true
	}
	steps := parseUpdateStepsParam(toolInfo.Parameters)
	summary := formatUpdateStepsProgress(steps, st.prevStepStatus)
	if !st.textSinceLastTool && summary != "" && summary != st.lastStepSummary {
		st.lastStepSummary = summary
		st.streamedText = true
		select {
		case as.events <- core.Event{Type: core.EventText, Content: summary}:
		case <-as.ctx.Done():
			return false
		}
	}
	return true
}

func (as *antigravitySession) handleStreamEvent(ev *agyStreamEvent, st *agyTurnState) {
	switch ev.Event {
	case "init":
		as.recordSessionID(ev.ConversationID)
	case "step_update":
		su := ev.StepUpdate
		if su == nil {
			return
		}
		if su.ConversationID != "" {
			as.recordSessionID(su.ConversationID)
		}
		switch su.StepType {
		case "agent_response":
			if su.ThinkingDelta != "" {
				select {
				case as.events <- core.Event{Type: core.EventThinking, Content: su.ThinkingDelta}:
				case <-as.ctx.Done():
					return
				}
			}
			if su.TextDelta != "" {
				st.streamedText = true
				if strings.TrimSpace(su.TextDelta) != "" {
					st.textSinceLastTool = true
				}
				select {
				case as.events <- core.Event{Type: core.EventText, Content: su.TextDelta}:
				case <-as.ctx.Done():
					return
				}
			}
		case "tool":
			toolName := su.ToolName
			if toolName == "" && su.ToolInfo != nil {
				toolName = su.ToolInfo.Name
			}
			state := strings.ToUpper(strings.TrimSpace(su.State))
			if state == "ACTIVE" && !st.seenToolStart[su.StepIndex] {
				st.seenToolStart[su.StepIndex] = true
				if toolName == "update_steps" && !as.emitUpdateStepsProgress(st, su.ToolInfo) {
					return
				}
				st.textSinceLastTool = false
				var input string
				if su.ToolInfo != nil {
					input = formatStreamToolInput(su.ToolInfo.Parameters)
				}
				select {
				case as.events <- core.Event{Type: core.EventToolUse, ToolName: toolName, ToolInput: input}:
				case <-as.ctx.Done():
					return
				}
			} else if state == "DONE" && !st.seenToolDone[su.StepIndex] {
				st.seenToolDone[su.StepIndex] = true
				if toolName == "update_steps" && !st.seenToolStart[su.StepIndex] && su.ToolInfo != nil {
					st.seenToolStart[su.StepIndex] = true
					if !as.emitUpdateStepsProgress(st, su.ToolInfo) {
						return
					}
					st.textSinceLastTool = false
					input := formatStreamToolInput(su.ToolInfo.Parameters)
					select {
					case as.events <- core.Event{Type: core.EventToolUse, ToolName: toolName, ToolInput: input}:
					case <-as.ctx.Done():
						return
					}
				}
				var output string
				if su.ToolInfo != nil {
					output = strings.TrimSpace(su.ToolInfo.Output)
					if output == "" && strings.TrimSpace(su.ToolInfo.Error) != "" {
						output = "Error: " + strings.TrimSpace(su.ToolInfo.Error)
					}
				}
				if output != "" {
					truncated := truncateRunes(output, 500)
					select {
					case as.events <- core.Event{Type: core.EventToolResult, ToolName: toolName, Content: truncated, ToolResult: truncated}:
					case <-as.ctx.Done():
						return
					}
				}
			}
		}
	case "result":
		if ev.Result != nil {
			if ev.Result.ConversationID != "" {
				as.recordSessionID(ev.Result.ConversationID)
			}
			st.finalResult = ev.Result
		}
	}
}

func formatStreamToolInput(params map[string]any) string {
	if len(params) == 0 {
		return ""
	}
	for _, key := range []string{"CommandLine", "command", "Path", "path", "Query", "query", "Url", "url"} {
		if v, ok := params[key].(string); ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return formatAgyToolInput(params)
}

func truncateRunes(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	return string(runes[:maxRunes]) + "..."
}

func snapshotAntigravitySessions(workDir string) map[string]bool {
	preEntries := make(map[string]bool)
	homeDir, err := os.UserHomeDir()
	if err != nil {
		return preEntries
	}

	convDir := filepath.Join(homeDir, ".gemini", "antigravity-cli", "conversations")
	if entries, err := os.ReadDir(convDir); err == nil {
		for _, entry := range entries {
			if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".db") {
				preEntries["db:"+entry.Name()] = true
			}
		}
	}

	slug := antigravityProjectSlug(workDir)
	chatsDir := filepath.Join(homeDir, ".gemini", "tmp", slug, "chats")
	if entries, err := os.ReadDir(chatsDir); err == nil {
		for _, entry := range entries {
			if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".jsonl") {
				preEntries["jsonl:"+entry.Name()] = true
			}
		}
	}
	return preEntries
}

func (as *antigravitySession) detectNewSessionID(preEntries map[string]bool, sendStartedAt time.Time) string {
	homeDir, err := os.UserHomeDir()
	if err != nil {
		return ""
	}

	// Prefer current Antigravity CLI storage: ~/.gemini/antigravity-cli/conversations/<id>.db
	if sid := detectNewAntigravityDBSession(homeDir, as.workDir, preEntries, sendStartedAt); sid != "" {
		return sid
	}

	// Legacy Gemini CLI-compatible layout: ~/.gemini/tmp/<slug>/chats/*.jsonl
	slug := antigravityProjectSlug(as.workDir)
	chatsDir := filepath.Join(homeDir, ".gemini", "tmp", slug, "chats")

	entries, err := os.ReadDir(chatsDir)
	if err != nil {
		return ""
	}

	type candidate struct {
		sessionID string
		modTime   time.Time
		diff      time.Duration
	}
	var candidates []candidate
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".jsonl") {
			continue
		}
		if preEntries["jsonl:"+entry.Name()] || preEntries[entry.Name()] {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		mod := info.ModTime()
		if !sendStartedAt.IsZero() && mod.Before(sendStartedAt.Add(-2*time.Second)) {
			continue
		}

		fpath := filepath.Join(chatsDir, entry.Name())
		file, err := os.Open(fpath)
		if err != nil {
			continue
		}
		scanner := bufio.NewScanner(file)
		scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
		if scanner.Scan() {
			var sf struct {
				SessionID string `json:"sessionId"`
			}
			if json.Unmarshal([]byte(scanner.Text()), &sf) == nil && sf.SessionID != "" {
				diff := time.Duration(0)
				if !sendStartedAt.IsZero() {
					if mod.After(sendStartedAt) {
						diff = mod.Sub(sendStartedAt)
					} else {
						diff = sendStartedAt.Sub(mod)
					}
				}
				candidates = append(candidates, candidate{
					sessionID: sf.SessionID,
					modTime:   mod,
					diff:      diff,
				})
			}
		}
		_ = file.Close()
	}
	if len(candidates) == 0 {
		return ""
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].diff == candidates[j].diff {
			return candidates[i].modTime.After(candidates[j].modTime)
		}
		return candidates[i].diff < candidates[j].diff
	})
	return candidates[0].sessionID
}

func detectNewAntigravityDBSession(homeDir, workDir string, preEntries map[string]bool, sendStartedAt time.Time) string {
	convDir := filepath.Join(homeDir, ".gemini", "antigravity-cli", "conversations")
	entries, err := os.ReadDir(convDir)
	if err != nil {
		return ""
	}

	type candidate struct {
		sessionID string
		modTime   time.Time
		diff      time.Duration
		wsMatch   bool
	}

	var matchedWorkspaces map[string]bool
	if sessions, err := listAntigravitySummarySessions(homeDir, workDir); err == nil && len(sessions) > 0 {
		matchedWorkspaces = make(map[string]bool, len(sessions))
		for _, s := range sessions {
			matchedWorkspaces[s.ID] = true
		}
	}

	var candidates []candidate
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".db") {
			continue
		}
		if preEntries["db:"+entry.Name()] {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		mod := info.ModTime()
		if !sendStartedAt.IsZero() && mod.Before(sendStartedAt.Add(-2*time.Second)) {
			continue
		}
		sid := strings.TrimSuffix(entry.Name(), ".db")
		if sid == "" {
			continue
		}
		diff := time.Duration(0)
		if !sendStartedAt.IsZero() {
			if mod.After(sendStartedAt) {
				diff = mod.Sub(sendStartedAt)
			} else {
				diff = sendStartedAt.Sub(mod)
			}
		}
		candidates = append(candidates, candidate{
			sessionID: sid,
			modTime:   mod,
			diff:      diff,
			wsMatch:   matchedWorkspaces[sid],
		})
	}
	if len(candidates) == 0 {
		return ""
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].wsMatch != candidates[j].wsMatch {
			return candidates[i].wsMatch
		}
		if candidates[i].diff == candidates[j].diff {
			return candidates[i].modTime.After(candidates[j].modTime)
		}
		return candidates[i].diff < candidates[j].diff
	})
	return candidates[0].sessionID
}

func (as *antigravitySession) RespondPermission(requestID string, result core.PermissionResult) error {
	if !as.alive.Load() {
		return fmt.Errorf("session is closed")
	}
	if as.permissionBridge == nil {
		return fmt.Errorf("antigravity: permission responses are only available in default mode")
	}
	return as.permissionBridge.RespondPermission(requestID, result)
}

func (as *antigravitySession) Events() <-chan core.Event {
	return as.events
}

func (as *antigravitySession) CurrentSessionID() string {
	v, _ := as.chatID.Load().(string)
	return v
}

func (as *antigravitySession) Alive() bool {
	return as.alive.Load()
}

func (as *antigravitySession) Close() error {
	as.alive.Store(false)
	as.cancel()
	if as.permissionBridge != nil {
		as.permissionBridge.Close()
	}
	done := make(chan struct{})
	go func() {
		as.wg.Wait()
		as.closeOnce.Do(func() {
			close(as.events)
		})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(8 * time.Second):
		slog.Warn("antigravitySession: close timed out")
	}
	return nil
}
