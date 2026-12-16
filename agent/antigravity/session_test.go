package antigravity

import (
	"context"
	"database/sql"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

func TestSlugify(t *testing.T) {
	tests := []struct {
		input string
		want  string
	}{
		{"cc-connect", "cc-connect"},
		{"Daily", "daily"},
		{"My Project", "my-project"},
		{"hello_world", "hello-world"},
		{"Test.123", "test-123"},
		{"---weird---", "weird"},
		{"", "project"},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got := slugify(tt.input)
			if got != tt.want {
				t.Errorf("slugify(%q) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestNormalizeMode(t *testing.T) {
	tests := []struct {
		input string
		want  string
	}{
		{"default", "default"},
		{"yolo", "yolo"},
		{"auto", "yolo"},
		{"force", "yolo"},
		{"plan", "plan"},
		{"sandbox", "plan"},
		{"invalid", "default"},
	}
	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got := normalizeMode(tt.input)
			if got != tt.want {
				t.Errorf("normalizeMode(%q) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestSession_ContinueSessionTreatedAsFresh(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	s, err := newAntigravitySession(context.Background(), "echo", nil, "/tmp", "", "default", core.ContinueSession, nil, 0)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if got := s.CurrentSessionID(); got != "" {
		t.Errorf("ContinueSession should be treated as fresh: chatID = %q, want empty", got)
	}
}

func TestBuildAntigravityArgs_PromptAtEnd(t *testing.T) {
	s, _ := newAntigravitySession(context.Background(), "echo", []string{"--verbose"}, "/tmp", "gemini-4-neon-high", "default", "", nil, 0)
	args := s.buildAntigravityArgs("sid-1", true, "plan", "/tmp/agy-config", "What is 1+1?")
	if len(args) < 2 {
		t.Fatalf("args too short: %v", args)
	}
	if args[len(args)-2] != "-p" || args[len(args)-1] != "What is 1+1?" {
		t.Fatalf("expected prompt to be final '-p <prompt>', got: %v", args)
	}
	if !contains(args, "--mode") || !contains(args, "plan") {
		t.Fatalf("expected --mode plan in args, got: %v", args)
	}
	if contains(args, "--sandbox") {
		t.Fatalf("did not expect legacy --sandbox in plan mode args, got: %v", args)
	}
	if !contains(args, "--gemini_dir=/tmp/agy-config") || !contains(args, "--print-timeout=24h") {
		t.Fatalf("expected isolated Agy config and extended print timeout, got: %v", args)
	}
	if !contains(args, "--verbose") {
		t.Fatalf("expected configured extra args, got: %v", args)
	}
	if !contains(args, "--model") || !contains(args, "gemini-4-neon-high") {
		t.Fatalf("expected --model gemini-4-neon-high in args, got: %v", args)
	}
	if !contains(args, "--output-format") || !contains(args, "stream-json") {
		t.Fatalf("expected --output-format stream-json in args, got: %v", args)
	}

	// Extra args specifying --model and --mode should not be duplicated.
	s2, _ := newAntigravitySession(context.Background(), "echo", []string{"--model=custom-m", "--mode=accept-edits"}, "/tmp", "gemini-4-neon-high", "plan", "", nil, 0)
	args2 := s2.buildAntigravityArgs("", false, "plan", "", "hi")
	modelFlags := 0
	modeFlags := 0
	for _, a := range args2 {
		if a == "--model" || strings.HasPrefix(a, "--model=") || a == "-m" {
			modelFlags++
		}
		if a == "--mode" || strings.HasPrefix(a, "--mode=") {
			modeFlags++
		}
	}
	if modelFlags != 1 || modeFlags != 1 {
		t.Fatalf("expected 1 model flag and 1 mode flag, got model=%d mode=%d in %v", modelFlags, modeFlags, args2)
	}
}

func TestBuildAntigravityArgs_RespectsExplicitOutputFormat(t *testing.T) {
	s, _ := newAntigravitySession(context.Background(), "echo", []string{"--output-format=text"}, "/tmp", "", "yolo", "", nil, 0)
	args := s.buildAntigravityArgs("", false, "yolo", "", "hello")
	count := 0
	for _, a := range args {
		if a == "--output-format" || strings.HasPrefix(a, "--output-format=") {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("expected exactly one --output-format flag, got %d in %v", count, args)
	}
}

func TestAntigravitySession_StreamJSONCapturesSessionIDAndResumes(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)
	workDir := t.TempDir()
	argsLog := filepath.Join(t.TempDir(), "args.log")

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-stream.sh")
	script := fmt.Sprintf(`#!/bin/sh
printf '%%s\n' "$*" >> %q
if echo "$*" | grep -q -- '--conversation conv-uuid-123'; then
  printf '{"event":"init","conversation_id":"conv-uuid-123"}\n'
  printf '{"event":"step_update","step_update":{"conversation_id":"conv-uuid-123","step_index":3,"state":"ACTIVE","step_type":"agent_response","text_delta":"ALPHA-7429"}}\n'
  printf '{"event":"result","result":{"conversation_id":"conv-uuid-123","status":"SUCCESS","response":"ALPHA-7429","usage":{"input_tokens":120,"output_tokens":8,"cache_read_tokens":90}}}\n'
else
  printf '{"event":"init","conversation_id":"conv-uuid-123"}\n'
  printf '{"event":"step_update","step_update":{"conversation_id":"conv-uuid-123","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"echo hi"}}}}\n'
  printf '{"event":"step_update","step_update":{"conversation_id":"conv-uuid-123","step_index":1,"state":"DONE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","output":"hi"}}}\n'
  printf '{"event":"step_update","step_update":{"conversation_id":"conv-uuid-123","step_index":2,"state":"ACTIVE","step_type":"agent_response","text_delta":"Saved "}}\n'
  printf '{"event":"step_update","step_update":{"conversation_id":"conv-uuid-123","step_index":2,"state":"DONE","step_type":"agent_response","text_delta":"OK"}}\n'
  printf '{"event":"result","result":{"conversation_id":"conv-uuid-123","status":"SUCCESS","response":"Saved OK","usage":{"input_tokens":500,"output_tokens":12,"cache_read_tokens":200}}}\n'
fi
`, argsLog)
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile fake agy: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	// Turn 1: fresh session captures conversation_id from stream-json
	if err := s.Send("remember ALPHA-7429", "", nil, nil); err != nil {
		t.Fatalf("Send turn 1: %v", err)
	}
	var (
		gotToolUse    bool
		gotToolResult bool
		textBuf       strings.Builder
		res1          core.Event
	)
	deadline := time.After(5 * time.Second)
turn1:
	for {
		select {
		case ev := <-s.Events():
			switch ev.Type {
			case core.EventToolUse:
				if ev.ToolName == "run_command" && ev.ToolInput == "echo hi" {
					gotToolUse = true
				}
			case core.EventToolResult:
				if ev.ToolName == "run_command" && ev.ToolResult == "hi" {
					gotToolResult = true
				}
			case core.EventText:
				textBuf.WriteString(ev.Content)
			case core.EventResult:
				res1 = ev
				break turn1
			}
		case <-deadline:
			t.Fatal("timeout waiting for turn 1 result")
		}
	}
	if s.CurrentSessionID() != "conv-uuid-123" {
		t.Fatalf("CurrentSessionID() = %q, want conv-uuid-123", s.CurrentSessionID())
	}
	if !gotToolUse || !gotToolResult {
		t.Fatalf("expected tool use (%v) and tool result (%v)", gotToolUse, gotToolResult)
	}
	if textBuf.String() != "Saved OK" {
		t.Fatalf("streamed text = %q, want %q", textBuf.String(), "Saved OK")
	}
	if res1.SessionID != "conv-uuid-123" || res1.Content != "Saved OK" || res1.InputTokens != 500 || res1.OutputTokens != 12 || res1.CacheReadInputTokens != 200 {
		t.Fatalf("unexpected turn 1 result event: %+v", res1)
	}

	// Turn 2: automatically resumes with --conversation conv-uuid-123
	if err := s.Send("what code?", "", nil, nil); err != nil {
		t.Fatalf("Send turn 2: %v", err)
	}
	textBuf.Reset()
	deadline = time.After(5 * time.Second)
turn2:
	for {
		select {
		case ev := <-s.Events():
			switch ev.Type {
			case core.EventText:
				textBuf.WriteString(ev.Content)
			case core.EventResult:
				if ev.Content != "ALPHA-7429" {
					t.Fatalf("turn 2 result content = %q, want ALPHA-7429", ev.Content)
				}
				break turn2
			}
		case <-deadline:
			t.Fatal("timeout waiting for turn 2 result")
		}
	}

	logged, err := os.ReadFile(argsLog)
	if err != nil {
		t.Fatalf("ReadFile argsLog: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(logged)), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 invocations, got %d: %q", len(lines), string(logged))
	}
	if strings.Contains(lines[0], "--conversation") {
		t.Fatalf("turn 1 should not pass --conversation: %s", lines[0])
	}
	if !strings.Contains(lines[1], "--conversation conv-uuid-123") {
		t.Fatalf("turn 2 should pass --conversation conv-uuid-123: %s", lines[1])
	}
}

func TestAntigravitySession_DetectsNewDBSessionInPlainTextFallback(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)
	workDir := t.TempDir()

	convDir := filepath.Join(homeDir, ".gemini", "antigravity-cli", "conversations")
	if err := os.MkdirAll(convDir, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(filepath.Join(convDir, "old-session.db"), []byte("old"), 0o600); err != nil {
		t.Fatalf("WriteFile old db: %v", err)
	}

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-plain.sh")
	script := fmt.Sprintf("#!/bin/sh\ntouch %q\nprintf 'plain reply\\n'\n", filepath.Join(convDir, "new-session-456.db"))
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile fake agy: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("hello", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	deadline := time.After(5 * time.Second)
	for {
		select {
		case ev := <-s.Events():
			if ev.Type == core.EventResult {
				if ev.SessionID != "new-session-456" {
					t.Fatalf("EventResult.SessionID = %q, want new-session-456", ev.SessionID)
				}
				return
			}
		case <-deadline:
			t.Fatal("timeout waiting for plain-text EventResult")
		}
	}
}

func TestDeleteSession_RejectsDotAndPreservesBrain(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	brain := filepath.Join(home, ".gemini", "antigravity-cli", "brain")
	for _, id := range []string{"first", "second"} {
		if err := os.MkdirAll(filepath.Join(brain, id), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	if err := (&Agent{}).DeleteSession(t.Context(), "."); err == nil {
		t.Error("DeleteSession accepted the brain directory")
	}
	if entries, err := os.ReadDir(brain); err != nil || len(entries) != 2 {
		t.Fatalf("expected both sessions to survive, got %v, %v", entries, err)
	}
}

func TestListAndDeleteAntigravitySummarySessions(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)

	workDir := filepath.Join(t.TempDir(), "my-workspace")
	otherDir := filepath.Join(t.TempDir(), "other-workspace")
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		t.Fatalf("MkdirAll workDir: %v", err)
	}
	if err := os.MkdirAll(otherDir, 0o755); err != nil {
		t.Fatalf("MkdirAll otherDir: %v", err)
	}

	cliDir := filepath.Join(homeDir, ".gemini", "antigravity-cli")
	convDir := filepath.Join(cliDir, "conversations")
	brainDir := filepath.Join(cliDir, "brain", "conv-1")
	if err := os.MkdirAll(convDir, 0o755); err != nil {
		t.Fatalf("MkdirAll convDir: %v", err)
	}
	if err := os.MkdirAll(brainDir, 0o755); err != nil {
		t.Fatalf("MkdirAll brainDir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(convDir, "conv-1.db"), []byte("db"), 0o600); err != nil {
		t.Fatalf("WriteFile conv-1.db: %v", err)
	}

	dbPath := filepath.Join(cliDir, "conversation_summaries.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("sql.Open: %v", err)
	}
	_, err = db.Exec(`
		CREATE TABLE conversation_summaries (
			conversation_id text PRIMARY KEY,
			title text NOT NULL DEFAULT '',
			preview text NOT NULL DEFAULT '',
			step_count integer NOT NULL DEFAULT 0,
			last_modified_time datetime NOT NULL,
			workspace_uris text NOT NULL,
			parent_conversation_id text NOT NULL DEFAULT ''
		);
	`)
	if err != nil {
		t.Fatalf("create table: %v", err)
	}

	wsURI := (&url.URL{Scheme: "file", Path: filepath.ToSlash(normalizeWorkspacePath(workDir))}).String()
	otherURI := (&url.URL{Scheme: "file", Path: filepath.ToSlash(normalizeWorkspacePath(otherDir))}).String()

	_, err = db.Exec(`
		INSERT INTO conversation_summaries (conversation_id, title, preview, step_count, last_modified_time, workspace_uris, parent_conversation_id) VALUES
		('conv-1', '', ?, 7, '2026-12-16 04:49:40.017435+00:00', ?, ''),
		('conv-sub', 'Subagent task', 'sub', 2, '2026-12-16 04:50:00+00:00', ?, 'conv-1'),
		('conv-other', 'Other project', 'other', 4, '2026-12-16 04:51:00+00:00', ?, '')
	`, "First line preview\nsecond line", fmt.Sprintf("[%q]", wsURI), fmt.Sprintf("[%q]", wsURI), fmt.Sprintf("[%q]", otherURI))
	if err != nil {
		t.Fatalf("insert rows: %v", err)
	}
	_ = db.Close()

	sessions, err := listAntigravitySessions(workDir)
	if err != nil {
		t.Fatalf("listAntigravitySessions: %v", err)
	}
	if len(sessions) != 1 {
		t.Fatalf("len(sessions) = %d, want 1: %+v", len(sessions), sessions)
	}
	if sessions[0].ID != "conv-1" || sessions[0].Summary != "First line preview" || sessions[0].MessageCount != 7 {
		t.Fatalf("unexpected session info: %+v", sessions[0])
	}
	if sessions[0].ModifiedAt.IsZero() {
		t.Fatalf("expected parsed ModifiedAt, got zero")
	}

	agent := &Agent{workDir: workDir, cmd: "/nonexistent/agy"}
	if err := agent.DeleteSession(context.Background(), "../escape"); err == nil {
		t.Fatal("expected error for traversal session id")
	}
	if err := agent.DeleteSession(context.Background(), "conv-1"); err != nil {
		t.Fatalf("DeleteSession(conv-1): %v", err)
	}
	if _, err := os.Stat(filepath.Join(convDir, "conv-1.db")); !os.IsNotExist(err) {
		t.Fatalf("conv-1.db should be deleted, stat err = %v", err)
	}
	if _, err := os.Stat(brainDir); !os.IsNotExist(err) {
		t.Fatalf("brain/conv-1 should be deleted, stat err = %v", err)
	}
	remaining, err := listAntigravitySessions(workDir)
	if err != nil {
		t.Fatalf("listAntigravitySessions after delete: %v", err)
	}
	if len(remaining) != 0 {
		t.Fatalf("expected 0 remaining sessions in summary DB after DeleteSession, got %+v", remaining)
	}

	// Verify DeleteSession forwards configEnv when invoking `agy conversations clean`.
	envOut := filepath.Join(t.TempDir(), "clean.env")
	fakeClean := filepath.Join(t.TempDir(), "fake-clean.sh")
	cleanScript := fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$AGY_TEST_PROXY\" > %q\nrm -f %q\n", envOut, filepath.Join(convDir, "conv-2.db"))
	if err := os.WriteFile(fakeClean, []byte(cleanScript), 0o755); err != nil {
		t.Fatalf("WriteFile fake-clean: %v", err)
	}
	if err := os.WriteFile(filepath.Join(convDir, "conv-2.db"), []byte("db2"), 0o600); err != nil {
		t.Fatalf("WriteFile conv-2.db: %v", err)
	}
	agent2 := &Agent{workDir: workDir, cmd: fakeClean, configEnv: []string{"AGY_TEST_PROXY=http://127.0.0.1:7890"}}
	if err := agent2.DeleteSession(context.Background(), "conv-2"); err != nil {
		t.Fatalf("DeleteSession(conv-2): %v", err)
	}
	gotEnv, err := os.ReadFile(envOut)
	if err != nil {
		t.Fatalf("read clean.env: %v", err)
	}
	if strings.TrimSpace(string(gotEnv)) != "http://127.0.0.1:7890" {
		t.Fatalf("clean env AGY_TEST_PROXY = %q, want http://127.0.0.1:7890", strings.TrimSpace(string(gotEnv)))
	}
}

func TestAntigravitySession_ResumePassesConversationID(t *testing.T) {
	if os.Getenv("GO_WANT_ANTIGRAVITY_HELPER") == "1" {
		argsPath := os.Getenv("CC_ANTIGRAVITY_ARGS_FILE")
		if argsPath == "" {
			os.Exit(2)
		}
		if err := os.WriteFile(argsPath, []byte(strings.Join(os.Args, "\x00")), 0o600); err != nil {
			os.Exit(2)
		}
		_, _ = io.WriteString(os.Stdout, "ok\n")
		os.Exit(0)
	}

	argsPath := t.TempDir() + string(os.PathSeparator) + "args"
	workDir := t.TempDir()
	s, err := newAntigravitySession(
		context.Background(),
		os.Args[0],
		[]string{"-test.run=TestAntigravitySession_ResumePassesConversationID", "--"},
		workDir,
		"",
		"default",
		"conversation-1",
		[]string{
			"GO_WANT_ANTIGRAVITY_HELPER=1",
			"CC_ANTIGRAVITY_ARGS_FILE=" + argsPath,
		},
		0,
	)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("second turn", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	select {
	case event := <-s.Events():
		if event.Type != core.EventText {
			t.Fatalf("first event type = %q, want %q", event.Type, core.EventText)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for helper output")
	}
	select {
	case event := <-s.Events():
		if event.Type != core.EventResult || !event.Done {
			t.Fatalf("completion event = %+v, want done EventResult", event)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timeout waiting for EventResult")
	}

	data, err := os.ReadFile(argsPath)
	if err != nil {
		t.Fatalf("read captured args: %v", err)
	}
	args := strings.Split(string(data), "\x00")
	if !contains(args, "--conversation") || !contains(args, "conversation-1") {
		t.Fatalf("resume args = %v, want --conversation conversation-1", args)
	}
	if !contains(args, "-p") || !contains(args, "second turn") {
		t.Fatalf("prompt args = %v, want -p second turn", args)
	}
}

func TestDefaultModeCreatesPermissionBridge(t *testing.T) {
	t.Setenv("HOME", t.TempDir())

	s, err := newAntigravitySession(context.Background(), "echo", nil, "/tmp", "", "default", "", nil, 0)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if s.permissionBridge == nil {
		t.Fatal("permissionBridge = nil, want default-mode permission bridge")
	}
	if _, err := os.Stat(filepath.Join(s.permissionBridge.AgyConfigDir(), "config", "hooks.json")); err != nil {
		t.Fatalf("stat Agy hook overlay: %v", err)
	}
}

func TestNonDefaultModesDoNotCreatePermissionBridge(t *testing.T) {
	for _, mode := range []string{"yolo", "plan"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("HOME", t.TempDir())

			s, err := newAntigravitySession(context.Background(), "echo", nil, "/tmp", "", mode, "", nil, 0)
			if err != nil {
				t.Fatalf("newAntigravitySession: %v", err)
			}
			defer func() { _ = s.Close() }()

			if s.permissionBridge != nil {
				t.Fatalf("permissionBridge = %v, want nil", s.permissionBridge)
			}
		})
	}
}

func TestRespondPermissionRequiresDefaultMode(t *testing.T) {
	s, err := newAntigravitySession(context.Background(), "echo", nil, "/tmp", "", "plan", "", nil, 0)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	err = s.RespondPermission("req", core.PermissionResult{Behavior: "allow"})
	if err == nil || !strings.Contains(err.Error(), "only available in default mode") {
		t.Fatalf("RespondPermission() error = %v, want default-mode error", err)
	}
}

func TestSendDoesNotHoldStdinOpen(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)

	workDir := t.TempDir()
	cmdPath := filepath.Join(t.TempDir(), "fake-agy.sh")
	script := "#!/bin/sh\ncat >/dev/null\nprintf 'done\\n'\n"
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile fake agy: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "default", "", nil, 2*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("hello", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	deadline := time.After(3 * time.Second)
	var text strings.Builder
	for {
		select {
		case ev := <-s.Events():
			switch ev.Type {
			case core.EventPermissionRequest:
				t.Fatal("unexpected permission request from unstructured stdout")
			case core.EventText:
				text.WriteString(ev.Content)
			case core.EventResult:
				if !strings.Contains(text.String(), "done") {
					t.Fatalf("text = %q, want done", text.String())
				}
				return
			}
		case <-deadline:
			t.Fatal("timeout waiting for agy process to receive stdin EOF")
		}
	}
}

func runFakeStreamTurn(t *testing.T, streamLines []string) []core.Event {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	workDir := t.TempDir()

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-stream.sh")
	var script strings.Builder
	script.WriteString("#!/bin/sh\ncat <<'__AGY_STREAM_EOF__'\n")
	for _, line := range streamLines {
		script.WriteString(line)
		script.WriteByte('\n')
	}
	script.WriteString("__AGY_STREAM_EOF__\n")
	if err := os.WriteFile(cmdPath, []byte(script.String()), 0o755); err != nil {
		t.Fatalf("WriteFile fake agy: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("test", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	var events []core.Event
	deadline := time.After(5 * time.Second)
	for {
		select {
		case ev := <-s.Events():
			events = append(events, ev)
			if ev.Type == core.EventResult && ev.Done {
				return events
			}
		case <-deadline:
			t.Fatalf("timeout waiting for EventResult; got %d events", len(events))
		}
	}
}

func TestAntigravitySession_UpdateStepsEmitsProgressWhenSilent(t *testing.T) {
	events := runFakeStreamTurn(t, []string{
		`{"event":"init","conversation_id":"conv-steps-1"}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Inspect config","status":"in_progress"},{"title":"Patch code","status":"pending"},{"title":"Run tests","status":"pending"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":2,"state":"DONE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","output":"OK"}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":4,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Inspect config","status":"done"},{"title":"Patch code","status":"in_progress"},{"title":"Run tests","status":"pending"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":4,"state":"DONE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","output":"OK"}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":6,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Inspect config","status":"done"},{"title":"Patch code","status":"done"},{"title":"Run tests","status":"done"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":6,"state":"DONE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","output":"OK"}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-1","step_index":7,"state":"ACTIVE","step_type":"agent_response","text_delta":"All tasks completed."}}`,
		`{"event":"result","result":{"conversation_id":"conv-steps-1","status":"SUCCESS","response":"All tasks completed."}}`,
	})

	type pair struct {
		typ     core.EventType
		content string
		tool    string
	}
	var got []pair
	for _, ev := range events {
		if ev.Type == core.EventText && ev.Content == "" {
			continue
		}
		if ev.Type == core.EventText || ev.Type == core.EventToolUse || ev.Type == core.EventResult {
			got = append(got, pair{typ: ev.Type, content: ev.Content, tool: ev.ToolName})
		}
	}

	want := []pair{
		{typ: core.EventText, content: "📋 进度（0/3）\n🔄 进行中：Inspect config"},
		{typ: core.EventToolUse, tool: "update_steps"},
		{typ: core.EventText, content: "📋 进度（1/3）\n✅ 已完成：Inspect config\n🔄 进行中：Patch code"},
		{typ: core.EventToolUse, tool: "update_steps"},
		{typ: core.EventToolUse, tool: "update_steps"},
		{typ: core.EventText, content: "All tasks completed."},
		{typ: core.EventResult, content: "All tasks completed."},
	}
	if len(got) != len(want) {
		t.Fatalf("events len = %d, want %d:\ngot:  %+v\nwant: %+v", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("event[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestAntigravitySession_UpdateStepsSkipsSyntheticWhenModelSpoke(t *testing.T) {
	events := runFakeStreamTurn(t, []string{
		`{"event":"init","conversation_id":"conv-steps-2"}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-2","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"Starting inspection now."}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-2","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Inspect config","status":"in_progress"},{"title":"Patch code","status":"pending"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-2","step_index":2,"state":"DONE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","output":"OK"}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-2","step_index":4,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Inspect config","status":"done"},{"title":"Patch code","status":"in_progress"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-2","step_index":4,"state":"DONE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","output":"OK"}}}`,
		`{"event":"result","result":{"conversation_id":"conv-steps-2","status":"SUCCESS","response":"Done."}}`,
	})

	var texts []string
	for _, ev := range events {
		if ev.Type == core.EventText && ev.Content != "" {
			texts = append(texts, ev.Content)
		}
	}
	wantTexts := []string{
		"Starting inspection now.",
		"📋 进度（1/2）\n✅ 已完成：Inspect config\n🔄 进行中：Patch code",
		"Done.",
	}
	if len(texts) != len(wantTexts) {
		t.Fatalf("texts = %q, want %q", texts, wantTexts)
	}
	for i := range wantTexts {
		if texts[i] != wantTexts[i] {
			t.Fatalf("texts[%d] = %q, want %q", i, texts[i], wantTexts[i])
		}
	}
}

func TestAntigravitySession_UpdateStepsDedupsAndShowsFailure(t *testing.T) {
	events := runFakeStreamTurn(t, []string{
		`{"event":"init","conversation_id":"conv-steps-3"}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-3","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":"[{\"title\":\"Step A\",\"status\":\"in_progress\"},{\"title\":\"Step B\",\"status\":\"pending\"}]"}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-3","step_index":3,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":"[{\"title\":\"Step A\",\"status\":\"in_progress\"},{\"title\":\"Step B\",\"status\":\"pending\"}]"}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-3","step_index":4,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Step A","status":"failed"},{"title":"Step B","status":"pending"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-3","step_index":5,"state":"ACTIVE","step_type":"agent_response","text_delta":"Step A failed."}}`,
		`{"event":"result","result":{"conversation_id":"conv-steps-3","status":"SUCCESS","response":"Step A failed."}}`,
	})

	var texts []string
	for _, ev := range events {
		if ev.Type == core.EventText && ev.Content != "" {
			texts = append(texts, ev.Content)
		}
	}
	wantTexts := []string{
		"📋 进度（0/2）\n🔄 进行中：Step A",
		"📋 进度（0/2）\n❌ 失败：Step A",
		"Step A failed.",
	}
	if len(texts) != len(wantTexts) {
		t.Fatalf("texts = %q, want %q", texts, wantTexts)
	}
	for i := range wantTexts {
		if texts[i] != wantTexts[i] {
			t.Fatalf("texts[%d] = %q, want %q", i, texts[i], wantTexts[i])
		}
	}
}

func TestAntigravitySession_FinalResponseGuardAfterTools(t *testing.T) {
	events := runFakeStreamTurn(t, []string{
		`{"event":"init","conversation_id":"conv-steps-4"}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-4","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"update_steps","tool_info":{"name":"update_steps","parameters":{"steps":[{"title":"Step A","status":"in_progress"}]}}}}`,
		`{"event":"step_update","step_update":{"conversation_id":"conv-steps-4","step_index":3,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"echo ok"}}}}`,
		`{"event":"result","result":{"conversation_id":"conv-steps-4","status":"SUCCESS","response":"Final fallback body"}}`,
	})

	var texts []string
	var sawResult bool
	for _, ev := range events {
		if ev.Type == core.EventText && ev.Content != "" {
			if sawResult {
				t.Fatalf("EventText %q emitted after EventResult", ev.Content)
			}
			texts = append(texts, ev.Content)
		}
		if ev.Type == core.EventResult {
			sawResult = true
		}
	}
	wantTexts := []string{
		"📋 进度（0/1）\n🔄 进行中：Step A",
		"Final fallback body",
	}
	if len(texts) != len(wantTexts) {
		t.Fatalf("texts = %q, want %q", texts, wantTexts)
	}
	for i := range wantTexts {
		if texts[i] != wantTexts[i] {
			t.Fatalf("texts[%d] = %q, want %q", i, texts[i], wantTexts[i])
		}
	}
}

func TestAntigravitySession_StreamErrorAndProcessErrorNoTrailingResult(t *testing.T) {
	t.Run("stream error event without result", func(t *testing.T) {
		events := runFakeStreamTurnUntilClose(t, []string{
			`{"event":"init","conversation_id":"conv-err-1"}`,
			`{"event":"error","error":{"message":"quota exceeded"}}`,
		}, false)
		assertSingleErrorWithoutResult(t, events, "quota exceeded")
	})

	t.Run("result error status does not double-emit EventResult", func(t *testing.T) {
		events := runFakeStreamTurnUntilClose(t, []string{
			`{"event":"init","conversation_id":"conv-err-2"}`,
			`{"event":"result","result":{"conversation_id":"conv-err-2","status":"ERROR","error":"upstream 502"}}`,
		}, false)
		assertSingleErrorWithoutResult(t, events, "upstream 502")
	})
}

func TestAntigravitySession_NonzeroExitPrefersStructuredError(t *testing.T) {
	for _, tc := range []struct{ name, line, want string }{
		{"result", `{"event":"result","result":{"status":"ERROR","error":"quota exceeded"}}`, "quota exceeded"},
		{"stream", `{"event":"error","error":{"message":"model unavailable"}}`, "model unavailable"},
		{"stderr fallback", "", "process diagnostic"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			events := runFakeStreamTurnUntilClose(t, []string{
				`{"event":"init","conversation_id":"conv-failed"}`, tc.line,
			}, true)
			assertSingleErrorWithoutResult(t, events, tc.want)
		})
	}
}

func TestAntigravitySession_InitOnlyExitReportsError(t *testing.T) {
	events := runFakeStreamTurnUntilClose(t, []string{
		`{"event":"init","conversation_id":"conv-init"}`,
	}, false)
	assertSingleErrorWithoutResult(t, events, "without a result")
}

func runFakeStreamTurnUntilClose(t *testing.T, streamLines []string, failProcess bool) []core.Event {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	workDir := t.TempDir()

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-err.sh")
	var script strings.Builder
	script.WriteString("#!/bin/sh\ncat <<'__AGY_ERR_EOF__'\n")
	for _, line := range streamLines {
		script.WriteString(line)
		script.WriteByte('\n')
	}
	script.WriteString("__AGY_ERR_EOF__\n")
	if failProcess {
		script.WriteString("echo 'process diagnostic' >&2\nexit 1\n")
	}
	if err := os.WriteFile(cmdPath, []byte(script.String()), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("test", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	var events []core.Event
	deadline := time.After(5 * time.Second)
	var afterErr <-chan time.Time
	for {
		select {
		case ev := <-s.Events():
			events = append(events, ev)
			if ev.Type == core.EventError && afterErr == nil {
				afterErr = time.After(200 * time.Millisecond)
			}
			if ev.Type == core.EventResult {
				return events
			}
		case <-afterErr:
			return events
		case <-deadline:
			return events
		}
	}
}

func assertSingleErrorWithoutResult(t *testing.T, events []core.Event, wantSubstr string) {
	t.Helper()
	var errCount, resCount int
	var errText string
	for _, ev := range events {
		if ev.Type == core.EventError {
			errCount++
			if ev.Error != nil {
				errText = ev.Error.Error()
			}
		}
		if ev.Type == core.EventResult {
			resCount++
		}
	}
	if errCount != 1 || !strings.Contains(errText, wantSubstr) {
		t.Fatalf("expected 1 EventError containing %q, got count=%d text=%q (events=%+v)", wantSubstr, errCount, errText, events)
	}
	if resCount != 0 {
		t.Fatalf("expected 0 EventResult after EventError, got %d (events=%+v)", resCount, events)
	}
}

func TestAntigravitySession_ContextUsageAndRuntimeModel(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)
	workDir := t.TempDir()

	sid := "conv-ctx-1"
	logDir := filepath.Join(homeDir, ".gemini", "antigravity-cli", "brain", sid, ".system_generated", "logs")
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	// Multi-step transcript: last PLANNER_RESPONSE represents the active context window load.
	transcript := strings.Join([]string{
		`{"step_index":1,"type":"PLANNER_RESPONSE","model":"gemini-4-neon-high","input_tokens":5000,"cache_read_tokens":40000,"output_tokens":300}`,
		`{"step_index":5,"type":"PLANNER_RESPONSE","model":"gemini-4-neon-high","input_tokens":2200,"cache_read_tokens":330000,"output_tokens":950}`,
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(logDir, "transcript.jsonl"), []byte(transcript), 0o600); err != nil {
		t.Fatalf("WriteFile transcript: %v", err)
	}

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-ctx.sh")
	script := "#!/bin/sh\n" +
		`printf '{"event":"init","conversation_id":"conv-ctx-1","init":{"model":"gemini-4-neon-high"}}\n'` + "\n" +
		`printf '{"event":"step_update","step_update":{"conversation_id":"conv-ctx-1","step_index":1,"state":"ACTIVE","step_type":"agent_response","text_delta":"Done"}}\n'` + "\n" +
		`printf '{"event":"result","result":{"conversation_id":"conv-ctx-1","status":"SUCCESS","response":"Done","usage":{"input_tokens":999999,"output_tokens":1250,"cache_read_tokens":370000}}}\n'` + "\n"
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "gemini-4-neon-high", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	if err := s.Send("check", "", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	var res core.Event
	deadline := time.After(5 * time.Second)
	for {
		select {
		case ev := <-s.Events():
			if ev.Type == core.EventResult && ev.Done {
				res = ev
				goto done
			}
		case <-deadline:
			t.Fatal("timeout waiting for EventResult")
		}
	}
done:
	if gotModel := s.GetModel(); gotModel != "gemini-4-neon-high" {
		t.Fatalf("GetModel() = %q, want gemini-4-neon-high", gotModel)
	}
	usage := s.GetContextUsage()
	if usage == nil {
		t.Fatal("GetContextUsage() = nil")
	}
	if usage.InputTokens != 2200 || usage.CachedInputTokens != 330000 || usage.UsedTokens != 332200 || usage.ContextWindow != 1_000_000 {
		t.Fatalf("unexpected GetContextUsage() = %+v", usage)
	}
	if res.InputTokens != 2200 || res.CacheReadInputTokens != 330000 {
		t.Fatalf("unexpected result tokens: in=%d cache=%d", res.InputTokens, res.CacheReadInputTokens)
	}
}

func TestAntigravitySession_ResumeIgnoresStaleTranscriptUsage(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	logDir := filepath.Join(home, ".gemini", "antigravity-cli", "brain", "resume", ".system_generated", "logs")
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(logDir, "transcript.jsonl")
	if err := os.WriteFile(path, []byte(`{"type":"PLANNER_RESPONSE","input_tokens":99999}`), 0o600); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(path, old, old); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, step string
		want       int
	}{
		{"step", `{"event":"step_update","step_update":{"usage":{"input_tokens":123}}}`, 123},
		{"result", `{"event":"init","conversation_id":"resume"}`, 456},
	} {
		t.Run(tc.name, func(t *testing.T) {
			script := "echo '" + tc.step + "'\n" + `echo '{"event":"result","result":{"usage":{"input_tokens":456}}}'`
			s, err := newAntigravitySession(t.Context(), "sh", []string{"-c", script}, home, "", "yolo", "resume", nil, 5*time.Second)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			if err := s.Send("resume", "", nil, nil); err != nil {
				t.Fatal(err)
			}
			select {
			case ev := <-s.Events():
				if ev.Type != core.EventResult || ev.InputTokens != tc.want {
					t.Fatalf("expected current turn input tokens %d, got %+v", tc.want, ev)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("timed out waiting for result")
			}
		})
	}
}

func TestAntigravitySession_AttachmentsPersistAcrossTurnsWithoutOverwrite(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	workDir := t.TempDir()
	promptsFile := filepath.Join(t.TempDir(), "prompts.log")

	cmdPath := filepath.Join(t.TempDir(), "fake-agy-attach.sh")
	script := fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$*\" >> %q\nprintf '{\"event\":\"result\",\"result\":{\"conversation_id\":\"conv-att\",\"status\":\"SUCCESS\",\"response\":\"ok\"}}\\n'\n", promptsFile)
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	s, err := newAntigravitySession(context.Background(), cmdPath, nil, workDir, "", "yolo", "", nil, 5*time.Second)
	if err != nil {
		t.Fatalf("newAntigravitySession: %v", err)
	}
	defer func() { _ = s.Close() }()

	waitResult := func() {
		deadline := time.After(5 * time.Second)
		for {
			select {
			case ev := <-s.Events():
				if ev.Type == core.EventResult && ev.Done {
					return
				}
			case <-deadline:
				t.Fatal("timeout waiting for EventResult")
			}
		}
	}

	err = s.Send("turn 1", "msg-1",
		[]core.ImageAttachment{{MimeType: "image/png", Data: []byte("png-1")}},
		[]core.FileAttachment{{FileName: "report.csv", Data: []byte("a,b\n1,2\n")}},
	)
	if err != nil {
		t.Fatalf("Send turn 1: %v", err)
	}
	waitResult()

	err = s.Send("turn 2", "msg-2",
		[]core.ImageAttachment{{MimeType: "image/png", Data: []byte("png-2")}},
		[]core.FileAttachment{{FileName: "report.csv", Data: []byte("a,b\n3,4\n")}},
	)
	if err != nil {
		t.Fatalf("Send turn 2: %v", err)
	}
	waitResult()

	f1 := filepath.Join(workDir, ".cc-connect", "attachments", "msg-1", "report.csv")
	f2 := filepath.Join(workDir, ".cc-connect", "attachments", "msg-2", "report.csv")
	d1, err := os.ReadFile(f1)
	if err != nil || string(d1) != "a,b\n1,2\n" {
		t.Fatalf("turn 1 file missing or overwritten: err=%v data=%q", err, string(d1))
	}
	d2, err := os.ReadFile(f2)
	if err != nil || string(d2) != "a,b\n3,4\n" {
		t.Fatalf("turn 2 file missing or wrong: err=%v data=%q", err, string(d2))
	}

	imgs1, _ := filepath.Glob(filepath.Join(workDir, ".cc-connect", "attachments", "msg-1", "img_*.png"))
	imgs2, _ := filepath.Glob(filepath.Join(workDir, ".cc-connect", "attachments", "msg-2", "img_*.png"))
	if len(imgs1) != 1 || len(imgs2) != 1 {
		t.Fatalf("expected persisted images across turns, got imgs1=%v imgs2=%v", imgs1, imgs2)
	}
}

func TestCappedTailBuffer_ExactFitIsNotTruncated(t *testing.T) {
	b := newCappedTailBuffer(5)
	_, _ = b.Write([]byte("12345"))
	if got := b.String(); got != "12345" {
		t.Fatalf("first write at capacity = %q, want 12345", got)
	}
}

func TestCappedTailBuffer_RetainsTailAndCapsSize(t *testing.T) {
	b := newCappedTailBuffer(10)
	_, _ = b.Write([]byte("12345"))
	if got := b.String(); got != "12345" {
		t.Fatalf("String() = %q, want 12345", got)
	}
	_, _ = b.Write([]byte("67890ABCDE"))
	got := b.String()
	want := "...(stderr truncated)\n67890ABCDE"
	if got != want {
		t.Fatalf("String() = %q, want %q", got, want)
	}

	_, _ = b.Write([]byte("XY"))
	got = b.String()
	want = "...(stderr truncated)\n890ABCDEXY"
	if got != want {
		t.Fatalf("String() after small append = %q, want %q", got, want)
	}
}

func contains(xs []string, want string) bool {
	for _, x := range xs {
		if strings.TrimSpace(x) == want {
			return true
		}
	}
	return false
}
