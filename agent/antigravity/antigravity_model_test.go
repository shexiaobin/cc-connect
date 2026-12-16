package antigravity

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/chenhg5/cc-connect/core"
)

func TestConfiguredModels_BoundaryConditions(t *testing.T) {
	a := &Agent{
		providers: []core.ProviderConfig{
			{Models: []core.ModelOption{{Name: "first"}}},
			{Models: []core.ModelOption{{Name: "second"}}},
		},
	}

	tests := []struct {
		name      string
		activeIdx int
		wantNil   bool
		wantName  string
	}{
		{name: "negative index", activeIdx: -1, wantNil: true},
		{name: "out of range", activeIdx: 2, wantNil: true},
		{name: "valid index", activeIdx: 1, wantName: "second"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a.activeIdx = tt.activeIdx
			got := a.configuredModels()
			if tt.wantNil {
				if got != nil {
					t.Fatalf("configuredModels() = %v, want nil", got)
				}
				return
			}
			if len(got) != 1 || got[0].Name != tt.wantName {
				t.Fatalf("configuredModels() = %v, want %q", got, tt.wantName)
			}
		})
	}
}

func TestGetModel_PrefersActiveProviderModel(t *testing.T) {
	a := &Agent{
		model: "gemini-2.5-flash",
		providers: []core.ProviderConfig{
			{Name: "google", Model: "gemini-2.5-pro"},
		},
		activeIdx: 0,
	}

	if got := a.GetModel(); got != "gemini-2.5-pro" {
		t.Fatalf("GetModel() = %q, want gemini-2.5-pro", got)
	}
}

func TestParseAgyModelsOutput(t *testing.T) {
	raw := "Fetching available models...\n" +
		"gemini-4-neon-high\tGemini 4 Neon (High)\n" +
		"gemini-4-neon-high\tDuplicate\n" +
		"gemini-4-carbon-medium\tGemini 4 Carbon (Medium)\n" +
		"invalid line without tab\n"
	got := parseAgyModelsOutput(raw)
	if len(got) != 2 {
		t.Fatalf("len = %d, want 2: %+v", len(got), got)
	}
	if got[0].Name != "gemini-4-neon-high" || got[0].Desc != "Gemini 4 Neon (High)" {
		t.Fatalf("got[0] = %+v", got[0])
	}
	if got[1].Name != "gemini-4-carbon-medium" || got[1].Desc != "Gemini 4 Carbon (Medium)" {
		t.Fatalf("got[1] = %+v", got[1])
	}
}

func TestAvailableModels_UsesCLIOutput(t *testing.T) {
	cmdPath := filepath.Join(t.TempDir(), "fake-agy.sh")
	script := "#!/bin/sh\nif [ \"$1\" = \"models\" ]; then\n  printf 'Fetching available models...\\n'\n  printf 'gemini-4-neon-high\\tGemini 4 Neon (High)\\n'\n  printf 'gemini-pro-orchestrator-neon\\tOrchestrator (Neon)\\n'\nfi\n"
	if err := os.WriteFile(cmdPath, []byte(script), 0o755); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	a := &Agent{cmd: cmdPath, activeIdx: -1}
	got := a.AvailableModels(context.Background())
	if len(got) != 2 || got[0].Name != "gemini-4-neon-high" || got[1].Name != "gemini-pro-orchestrator-neon" {
		t.Fatalf("AvailableModels() = %+v", got)
	}
}

func TestPermissionModes_PlanDescribesModeFlag(t *testing.T) {
	for _, mode := range (&Agent{}).PermissionModes() {
		if mode.Key == "plan" {
			if !strings.Contains(mode.Desc, "--mode plan") || !strings.Contains(mode.DescZh, "--mode plan") {
				t.Fatalf("plan descriptions should match the CLI flag: %+v", mode)
			}
			return
		}
	}
	t.Fatal("missing plan mode")
}

func TestAgent_ConcurrentSetWorkDirAndDirectoryReads(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	dirs := []string{t.TempDir(), t.TempDir()}
	a := &Agent{workDir: dirs[0]}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := range 10 {
			a.SetWorkDir(dirs[i%2])
		}
	}()
	for range 10 {
		a.SkillDirs()
		a.CommandDirs()
		a.ProjectMemoryFile()
	}
	<-done
}

func TestSkillDirs_IncludesAgentsAndGemini(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("HOME", homeDir)
	workDir := filepath.Join(t.TempDir(), "ws")

	a := &Agent{workDir: workDir}
	dirs := a.SkillDirs()
	want := []string{
		filepath.Join(workDir, ".agents", "skills"),
		filepath.Join(workDir, ".gemini", "skills"),
		filepath.Join(homeDir, ".agents", "skills"),
		filepath.Join(homeDir, ".gemini", "skills"),
	}
	if len(dirs) != len(want) {
		t.Fatalf("SkillDirs() = %v, want %v", dirs, want)
	}
	for i := range want {
		if dirs[i] != want[i] {
			t.Fatalf("SkillDirs()[%d] = %q, want %q", i, dirs[i], want[i])
		}
	}
}
