package antigravity

import (
	"bufio"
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
	"syscall"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

const (
	agyMaxStderrBytes        = 64 * 1024
	agyDefaultContextWindow  = 1_000_000
	agyTranscriptTailMaxRead = 256 * 1024
)

var agyKillGrace = 2 * time.Second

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
	runtimeModel     atomic.Value // stores string from init/transcript
	ctx              context.Context
	cancel           context.CancelFunc
	wg               sync.WaitGroup
	alive            atomic.Bool
	permissionBridge *agyPermissionBridge

	usageMu   sync.RWMutex
	lastUsage *core.ContextUsage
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

	// Save images and files into the workspace without overwriting earlier turns.
	attachMessageID := strings.TrimSpace(messageID)
	if attachMessageID == "" && (len(images) > 0 || len(files) > 0) {
		attachMessageID = fmt.Sprintf("agy_%d", time.Now().UnixNano())
	}

	absWorkDir, err := filepath.Abs(as.workDir)
	if err != nil {
		absWorkDir = as.workDir
	}
	attachDir := filepath.Join(absWorkDir, ".cc-connect", "attachments")
	if safeMid := sanitizeAttachmentSegment(attachMessageID); safeMid != "" {
		attachDir = filepath.Join(attachDir, safeMid)
	}
	if len(images) > 0 && os.MkdirAll(attachDir, 0o755) != nil {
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
		fname := fmt.Sprintf("img_%d_%d%s", time.Now().UnixNano(), i, ext)
		fpath := filepath.Join(attachDir, fname)
		if err := os.WriteFile(fpath, img.Data, 0o600); err == nil {
			imageRefs = append(imageRefs, fpath)
		}
	}

	var fileRefs []string
	if len(files) > 0 {
		fileRefs = core.SaveFilesToDisk(as.workDir, attachMessageID, files)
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
		fullPrompt = core.AppendFileRefs(fullPrompt, fileRefs)
	}
	agyConfigDir := ""
	if as.permissionBridge != nil {
		agyConfigDir = as.permissionBridge.AgyConfigDir()
	}
	args := as.buildAntigravityArgs(chatID, isResume, as.mode, agyConfigDir, fullPrompt)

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
	turnDone := make(chan struct{})
	grace := agyKillGrace
	prepareCmdForKill(cmd)
	cmd.Cancel = func() error {
		go terminateAgyProcess(cmd, turnDone, grace)
		return nil
	}
	cmd.WaitDelay = grace + time.Second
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

	stderrBuf := newCappedTailBuffer(agyMaxStderrBytes)
	cmd.Stderr = stderrBuf

	sendStartedAt := time.Now()
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("antigravitySession: start: %w", err)
	}

	started = true
	as.wg.Add(1)
	go func() {
		defer cancel()
		as.readLoop(ctx, cmd, stdout, stderrBuf, turnDone, preEntries, sendStartedAt)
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
	if model := strings.TrimSpace(as.model); model != "" && !hasModelFlag(as.extraArgs) {
		args = append(args, "--model", model)
	}
	if isResume {
		args = append(args, "--conversation", chatID)
	}
	switch mode {
	case "yolo":
		args = append(args, "--dangerously-skip-permissions")
	case "plan":
		if !hasModeFlag(as.extraArgs) {
			args = append(args, "--mode", "plan")
		}
	}
	args = append(args, "-p", fullPrompt)
	return args
}

func hasOutputFormatFlag(args []string) bool {
	return hasNamedFlag(args, "--output-format")
}

func hasModelFlag(args []string) bool {
	return hasNamedFlag(args, "--model") || hasNamedFlag(args, "-m")
}

func hasModeFlag(args []string) bool {
	return hasNamedFlag(args, "--mode")
}

func hasNamedFlag(args []string, flag string) bool {
	prefix := flag + "="
	for _, arg := range args {
		if arg == flag || strings.HasPrefix(arg, prefix) {
			return true
		}
	}
	return false
}

func sanitizeAttachmentSegment(seg string) string {
	seg = strings.TrimSpace(seg)
	if seg == "" || seg == "." || seg == ".." {
		return ""
	}
	var b strings.Builder
	for _, r := range seg {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	cleaned := strings.Trim(b.String(), "._")
	if cleaned == "" || cleaned == "." || cleaned == ".." {
		return ""
	}
	return cleaned
}

func terminateAgyProcess(cmd *exec.Cmd, done <-chan struct{}, grace time.Duration) {
	_ = signalProcessGroup(cmd, syscall.SIGTERM)
	select {
	case <-done:
	case <-time.After(grace):
	}
	_ = forceKillCmd(cmd)
}

type cappedTailBuffer struct {
	mu        sync.Mutex
	maxBytes  int
	buf       []byte
	truncated bool
}

func newCappedTailBuffer(maxBytes int) *cappedTailBuffer {
	return &cappedTailBuffer{maxBytes: maxBytes}
}

func (b *cappedTailBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.maxBytes <= 0 {
		return len(p), nil
	}
	if len(p) > b.maxBytes {
		b.buf = append(b.buf[:0], p[len(p)-b.maxBytes:]...)
		b.truncated = true
		return len(p), nil
	}
	excess := len(b.buf) + len(p) - b.maxBytes
	if excess > 0 {
		copy(b.buf, b.buf[excess:])
		b.buf = b.buf[:len(b.buf)-excess]
		b.truncated = true
	}
	b.buf = append(b.buf, p...)
	return len(p), nil
}

func (b *cappedTailBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.buf) == 0 {
		return ""
	}
	if b.truncated {
		return "...(stderr truncated)\n" + string(b.buf)
	}
	return string(b.buf)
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

type agyInitPayload struct {
	Model string `json:"model"`
}

type agyStreamEvent struct {
	Event          string            `json:"event"`
	ConversationID string            `json:"conversation_id"`
	Init           *agyInitPayload   `json:"init"`
	StepUpdate     *agyStepUpdate    `json:"step_update"`
	Result         *agyResultPayload `json:"result"`
	Error          json.RawMessage   `json:"error"`
	Message        string            `json:"message"`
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
	lastStepUsage     *agyUsage
	streamErr         string
	readErr           error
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

func (as *antigravitySession) readLoop(ctx context.Context, cmd *exec.Cmd, stdout io.ReadCloser, stderrBuf *cappedTailBuffer, turnDone chan struct{}, preEntries map[string]bool, sendStartedAt time.Time) {
	defer as.wg.Done()

	st := newAgyTurnState()

	defer func() {
		err := cmd.Wait()
		// Cancellation closes stdout before the process finishes its SIGTERM cleanup.
		close(turnDone)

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
		} else if st.streamErr != "" {
			resultErr = fmt.Errorf("%s", st.streamErr)
		} else if st.readErr != nil {
			resultErr = st.readErr
		}

		var emitErr error
		if resultErr != nil {
			slog.Error("antigravitySession: turn failed", "error", resultErr)
			emitErr = resultErr
		} else if err != nil {
			stderrMsg := strings.TrimSpace(stderrBuf.String())
			if stderrMsg != "" {
				slog.Error("antigravitySession: process failed", "error", err, "stderr", stderrMsg)
				emitErr = fmt.Errorf("%s", stderrMsg)
			} else if as.ctx.Err() == nil {
				if ctx.Err() != nil {
					emitErr = fmt.Errorf("antigravity turn failed: %w", ctx.Err())
				} else {
					emitErr = fmt.Errorf("antigravity process exited: %w", err)
				}
			}
		} else if st.sawStreamJSON && st.finalResult == nil && !st.streamedText && len(st.seenToolStart) == 0 && as.ctx.Err() == nil {
			emitErr = fmt.Errorf("antigravity stream ended without a result, response text or tool call")
		}

		if emitErr != nil {
			select {
			case as.events <- core.Event{Type: core.EventError, Error: emitErr}:
			case <-as.ctx.Done():
			}
			return
		}

		// Ensure the final response text is surfaced if tools ran and no trailing
		// agent_response text delta was emitted before result.
		if st.sawStreamJSON && !st.textSinceLastTool && len(st.seenToolStart) > 0 && st.finalResult != nil && strings.TrimSpace(st.finalResult.Response) != "" {
			select {
			case as.events <- core.Event{Type: core.EventText, Content: st.finalResult.Response}:
			case <-as.ctx.Done():
			}
		}

		usage := as.resolveTurnContextUsage(sid, st, sendStartedAt)
		as.storeContextUsage(usage)

		resEvt := core.Event{
			Type:      core.EventResult,
			SessionID: sid,
			Done:      true,
		}
		if st.finalResult != nil && st.finalResult.Response != "" {
			resEvt.Content = st.finalResult.Response
		}
		if usage != nil {
			resEvt.InputTokens = usage.InputTokens
			resEvt.OutputTokens = usage.OutputTokens
			resEvt.CacheReadInputTokens = usage.CachedInputTokens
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
							st.readErr = fmt.Errorf("read stdout: %w", err)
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
				st.readErr = fmt.Errorf("read stdout: %w", err)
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
		if ev.Init != nil && strings.TrimSpace(ev.Init.Model) != "" {
			as.runtimeModel.Store(strings.TrimSpace(ev.Init.Model))
		}
	case "step_update":
		su := ev.StepUpdate
		if su == nil {
			return
		}
		if su.ConversationID != "" {
			as.recordSessionID(su.ConversationID)
		}
		if su.Usage != nil {
			usageCopy := *su.Usage
			st.lastStepUsage = &usageCopy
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
	case "error":
		if msg := extractAgyStreamError(ev); msg != "" {
			st.streamErr = msg
		} else {
			st.streamErr = "antigravity stream error"
		}
	}
}

func extractAgyStreamError(ev *agyStreamEvent) string {
	if ev == nil {
		return ""
	}
	if len(ev.Error) > 0 {
		var strErr string
		if json.Unmarshal(ev.Error, &strErr) == nil && strings.TrimSpace(strErr) != "" {
			return strings.TrimSpace(strErr)
		}
		var objErr struct {
			Message string `json:"message"`
			Error   string `json:"error"`
		}
		if json.Unmarshal(ev.Error, &objErr) == nil {
			if msg := strings.TrimSpace(objErr.Message); msg != "" {
				return msg
			}
			if msg := strings.TrimSpace(objErr.Error); msg != "" {
				return msg
			}
		}
	}
	return strings.TrimSpace(ev.Message)
}

func antigravityContextWindow(model string) int {
	return agyDefaultContextWindow
}

func contextUsageFromAgyUsage(u *agyUsage, model string) *core.ContextUsage {
	if u == nil {
		return nil
	}
	used := u.InputTokens + u.CacheReadTokens
	total := used + u.OutputTokens
	if used <= 0 && u.TotalTokens > 0 {
		used = u.TotalTokens
		total = u.TotalTokens
	}
	return &core.ContextUsage{
		UsedTokens:        used,
		TotalTokens:       total,
		InputTokens:       u.InputTokens,
		CachedInputTokens: u.CacheReadTokens,
		OutputTokens:      u.OutputTokens,
		ContextWindow:     antigravityContextWindow(model),
	}
}

func (as *antigravitySession) resolveTurnContextUsage(sid string, st *agyTurnState, sendStartedAt time.Time) *core.ContextUsage {
	if sid != "" {
		if homeDir, err := os.UserHomeDir(); err == nil {
			if usage, tModel := readLatestTranscriptUsage(homeDir, sid, sendStartedAt); usage != nil {
				if tModel != "" && as.GetModel() == "" {
					as.runtimeModel.Store(tModel)
				}
				return usage
			}
		}
	}
	model := as.GetModel()
	if st.lastStepUsage != nil {
		return contextUsageFromAgyUsage(st.lastStepUsage, model)
	}
	if st.finalResult != nil && st.finalResult.Usage != nil {
		return contextUsageFromAgyUsage(st.finalResult.Usage, model)
	}
	return nil
}

func readLatestTranscriptUsage(homeDir, conversationID string, sendStartedAt time.Time) (*core.ContextUsage, string) {
	if strings.TrimSpace(homeDir) == "" || strings.TrimSpace(conversationID) == "" {
		return nil, ""
	}
	path := filepath.Join(homeDir, ".gemini", "antigravity-cli", "brain", conversationID, ".system_generated", "logs", "transcript.jsonl")
	f, err := os.Open(path)
	if err != nil {
		return nil, ""
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil || info.Size() == 0 || info.ModTime().Before(sendStartedAt.Add(-2*time.Second)) {
		return nil, ""
	}
	offset := int64(0)
	if info.Size() > agyTranscriptTailMaxRead {
		offset = info.Size() - agyTranscriptTailMaxRead
		if _, err := f.Seek(offset, io.SeekStart); err != nil {
			return nil, ""
		}
	}

	reader := bufio.NewReader(f)
	if offset > 0 {
		// Discard partial line when seeking into the middle of the file.
		if _, err := reader.ReadString('\n'); err != nil && err != io.EOF {
			return nil, ""
		}
	}

	var (
		latest      *core.ContextUsage
		latestModel string
	)
	for {
		line, readErr := reader.ReadString('\n')
		trimmed := strings.TrimSpace(line)
		if trimmed != "" && strings.HasPrefix(trimmed, "{") {
			var rec struct {
				Type            string `json:"type"`
				Model           string `json:"model"`
				InputTokens     int    `json:"input_tokens"`
				CacheReadTokens int    `json:"cache_read_tokens"`
				OutputTokens    int    `json:"output_tokens"`
			}
			if json.Unmarshal([]byte(trimmed), &rec) == nil && rec.Type == "PLANNER_RESPONSE" &&
				(rec.InputTokens > 0 || rec.CacheReadTokens > 0) {
				model := strings.TrimSpace(rec.Model)
				used := rec.InputTokens + rec.CacheReadTokens
				latest = &core.ContextUsage{
					UsedTokens:        used,
					TotalTokens:       used + rec.OutputTokens,
					InputTokens:       rec.InputTokens,
					CachedInputTokens: rec.CacheReadTokens,
					OutputTokens:      rec.OutputTokens,
					ContextWindow:     antigravityContextWindow(model),
				}
				latestModel = model
			}
		}
		if readErr != nil {
			break
		}
	}
	return latest, latestModel
}

func (as *antigravitySession) storeContextUsage(usage *core.ContextUsage) {
	as.usageMu.Lock()
	defer as.usageMu.Unlock()
	if usage == nil {
		as.lastUsage = nil
		return
	}
	copyUsage := *usage
	as.lastUsage = &copyUsage
}

func (as *antigravitySession) GetContextUsage() *core.ContextUsage {
	as.usageMu.RLock()
	defer as.usageMu.RUnlock()
	if as.lastUsage == nil {
		return nil
	}
	copyUsage := *as.lastUsage
	return &copyUsage
}

func (as *antigravitySession) GetModel() string {
	if v, ok := as.runtimeModel.Load().(string); ok && strings.TrimSpace(v) != "" {
		return strings.TrimSpace(v)
	}
	return strings.TrimSpace(as.model)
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
