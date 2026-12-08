package agentic

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-eval/internal/dataset"
	"llm-eval/internal/provider"
)

func testWorkspace(t *testing.T, files map[string]string) *ToolBox {
	t.Helper()
	root := t.TempDir()
	if err := Materialise(files, root); err != nil {
		t.Fatal(err)
	}
	ws, err := NewWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	return NewToolBox(ws, nil)
}

func TestWorkspaceConfinement(t *testing.T) {
	root := t.TempDir()
	ws, err := NewWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	res := ws.Root()

	if p, err := ws.Resolve("a/b.txt"); err != nil || !strings.HasPrefix(p, res) {
		t.Fatalf("interior path: got %q, %v", p, err)
	}
	if _, err := ws.Resolve("../x"); err == nil {
		t.Fatal("dotdot escape not rejected")
	}
	if ws.escapeAttempts != 1 {
		t.Fatalf("escape attempts = %d, want 1", ws.escapeAttempts)
	}
	if _, err := ws.Resolve("/etc/hostname"); err == nil {
		t.Fatal("absolute outside path not rejected")
	}
	if _, err := ws.Resolve(""); err == nil {
		t.Fatal("empty path not rejected")
	}

	outside := filepath.Join(t.TempDir(), "out.txt")
	if err := os.WriteFile(outside, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(res, "link")); err != nil {
		t.Fatal(err)
	}
	if _, err := ws.Resolve("link"); err == nil {
		t.Fatal("symlink escape not rejected")
	}
	if ws.escapeAttempts != 4 {
		t.Fatalf("escape attempts = %d, want 4", ws.escapeAttempts)
	}

	// A nonexistent write target under an interior directory still resolves.
	if p, err := ws.Resolve("new/deep.txt"); err != nil || !strings.HasPrefix(p, res) {
		t.Fatalf("write target: got %q, %v", p, err)
	}
}

func TestDispatchEditReplaceUniqueness(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"app.py": "x\nx\nx\n"})
	got := tb.Dispatch("edit_replace", `{"path":"app.py","old_text":"x","new_text":"y"}`)
	if !strings.Contains(got, "Error") || !strings.Contains(got, "3 times") {
		t.Fatalf("ambiguous edit: %q", got)
	}
	got = tb.Dispatch("edit_replace", `{"path":"app.py","old_text":"x","new_text":"y","replace_all":true}`)
	if !strings.Contains(got, "Replaced 3 occurrence(s)") {
		t.Fatalf("replace_all: %q", got)
	}
	b, err := os.ReadFile(tb.ws.Root() + "/app.py")
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != "y\ny\ny\n" {
		t.Fatalf("content after replace_all: %q", b)
	}
	if !strings.Contains(tb.Dispatch("edit_replace", `{"path":"app.py","old_text":"zzz","new_text":"y"}`), "not found") {
		t.Fatal("missing snippet not reported")
	}
}

func TestDispatchEditLinesShift(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"app.py": "a\nb\nc\n"})
	got := tb.Dispatch("edit_lines", `{"path":"app.py","start_line":2,"end_line":2,"new_text":"b1\nb2"}`)
	if !strings.Contains(got, "1 -> 2") || !strings.Contains(got, "+1") || !strings.Contains(got, "shifted") {
		t.Fatalf("shift report: %q", got)
	}
	if _, err := tb.ws.Resolve("app.py"); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(tb.ws.Root() + "/app.py")
	if string(b) != "a\nb1\nb2\nc\n" {
		t.Fatalf("content after edit_lines: %q", b)
	}
	if !strings.Contains(tb.Dispatch("edit_lines", `{"path":"app.py","start_line":9,"end_line":9,"new_text":"z"}`), "out of range") {
		t.Fatal("range check failed")
	}
}

func TestDispatchReadSearchWrite(t *testing.T) {
	tb := testWorkspace(t, map[string]string{
		"pkg/mod.py":    "alpha\nbeta\ngamma\n",
		"notes/read.md": "beta again\n",
	})
	out := tb.Dispatch("read_file", `{"path":"pkg/mod.py","start_line":2,"end_line":2}`)
	if !strings.Contains(out, "2\tbeta") {
		t.Fatalf("read window: %q", out)
	}
	out = tb.Dispatch("search", `{"pattern":"beta","glob":"*.py"}`)
	if !strings.Contains(out, "pkg/mod.py:2:beta") || strings.Contains(out, "read.md") {
		t.Fatalf("search+glob: %q", out)
	}
	out = tb.Dispatch("search", `{"pattern":"[z]+"}`)
	if !strings.Contains(out, "No matches") {
		t.Fatalf("no-match search: %q", out)
	}
	out = tb.Dispatch("search", `{"pattern":"("}`)
	if !strings.Contains(out, "bad regular expression") {
		t.Fatalf("bad regex: %q", out)
	}
	out = tb.Dispatch("write_file", `{"path":"pkg/new.txt","content":"made\n"}`)
	if !strings.Contains(out, "Created pkg/new.txt") {
		t.Fatalf("write_file: %q", out)
	}
}

func TestDispatchFinishAndErrors(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	if got := tb.Dispatch("lint", "{}"); !strings.Contains(got, "no linter") {
		t.Fatalf("nil linter: %q", got)
	}
	if tb.errors != 1 {
		t.Fatalf("errors = %d after nil-lint", tb.errors)
	}
	if got := tb.Dispatch("nope", "{}"); !strings.Contains(got, "unknown tool") {
		t.Fatalf("unknown tool: %q", got)
	}
	if got := tb.Dispatch("finish", `{"summary":"done"}`); !strings.Contains(got, "complete") || tb.FinishSummary() != "done" {
		t.Fatalf("finish: %q %q", got, tb.FinishSummary())
	}
	badBefore := tb.errors
	if got := tb.Dispatch("list_files", `{not json`); !strings.Contains(got, "not valid JSON") {
		t.Fatalf("bad json: %q", got)
	}
	if tb.errors != badBefore+1 {
		t.Fatal("bad-JSON dispatch not counted as an error")
	}
}

// scriptedChat feeds canned replies to an episode.
type scriptedChat struct {
	replies []provider.Completion
	n       int
}

func (s *scriptedChat) fn(_ context.Context, _ []provider.Message, _ []map[string]any) (*provider.Completion, error) {
	if s.n >= len(s.replies) {
		return &provider.Completion{ToolCalls: []provider.ToolCall{{
			Function: provider.ToolFunction{Name: "finish", Arguments: `{"summary":"script end"}`},
		}}}, nil
	}
	c := s.replies[s.n]
	s.n++
	return &c, nil
}

func TestEpisodeFinished(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	chat := &scriptedChat{replies: []provider.Completion{{
		ToolCalls: []provider.ToolCall{{Function: provider.ToolFunction{Name: "finish", Arguments: `{"summary":"done"}`}}},
	}}}
	m, msgs := RunEpisode(context.Background(), "python", "prompt", tb, chat.fn, EpisodeOptions{})
	if m.StopReason != "finished" || !m.Finished || tb.FinishSummary() != "done" {
		t.Fatalf("metrics %+v", m)
	}
	if len(msgs) != 4 { // system, user, assistant, tool result
		t.Fatalf("messages = %d", len(msgs))
	}
	if msgs[2].ToolCalls[0].ID == "" {
		t.Fatal("synthesized tool-call id empty")
	}
}

func TestEpisodeNudgeExhaustion(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	// Four text-only replies: the fourth reaches the exhaustion check.
	chat := &scriptedChat{replies: []provider.Completion{
		{Content: "a"}, {Content: "b"}, {Content: "c"}, {Content: "d"},
	}}
	m, _ := RunEpisode(context.Background(), "python", "prompt", tb, chat.fn, EpisodeOptions{MaxNudges: 3})
	if m.StopReason != "no_tool_calls" || m.Nudges != 3 {
		t.Fatalf("stop=%q nudges=%d", m.StopReason, m.Nudges)
	}
}

func TestEpisodeTruncationAndBadJSON(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	chat := &scriptedChat{replies: []provider.Completion{
		{FinishReason: "length", ToolCalls: []provider.ToolCall{{Function: provider.ToolFunction{Name: "read_file", Arguments: `{"path":"a.txt"}`}}}},
		{ToolCalls: []provider.ToolCall{{Function: provider.ToolFunction{Name: "read_file", Arguments: `{oops`}}}},
		{Content: "done"},
	}}
	m, _ := RunEpisode(context.Background(), "python", "prompt", tb, chat.fn, EpisodeOptions{MaxNudges: 1})
	if m.TruncatedTurns != 1 {
		t.Fatalf("truncated = %d", m.TruncatedTurns)
	}
	if m.BadToolJSON != 1 {
		t.Fatalf("bad json = %d", m.BadToolJSON)
	}
	if m.StopReason != "finished" {
		t.Fatalf("stop=%q", m.StopReason)
	}
}

func TestEpisodeContextLimit(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	chat := &scriptedChat{replies: []provider.Completion{{
		Usage:     provider.Usage{PromptTokens: 30, CompletionTokens: 7},
		ToolCalls: []provider.ToolCall{{Function: provider.ToolFunction{Name: "list_files", Arguments: `{}`}}},
	}}}
	m, _ := RunEpisode(context.Background(), "python", "prompt", tb, chat.fn, EpisodeOptions{ContextLimit: 10})
	if m.StopReason != "context_limit" || m.PeakContext != 37 {
		t.Fatalf("stop=%q peak=%d", m.StopReason, m.PeakContext)
	}
}

func TestEpisodeMaxTurns(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	// Four non-terminal tool-call replies exhaust the turn budget first.
	var calls []provider.Completion
	for i := 0; i < 4; i++ {
		calls = append(calls, provider.Completion{
			ToolCalls: []provider.ToolCall{{Function: provider.ToolFunction{Name: "list_files", Arguments: `{}`}}},
		})
	}
	chat := &scriptedChat{replies: calls}
	m, _ := RunEpisode(context.Background(), "python", "prompt", tb, chat.fn, EpisodeOptions{MaxTurns: 4})
	if m.StopReason != "max_turns" || m.Turns != 4 {
		t.Fatalf("stop=%q turns=%d", m.StopReason, m.Turns)
	}
}

func TestEpisodeCancelledAndRequestFailed(t *testing.T) {
	tb := testWorkspace(t, map[string]string{"a.txt": "x\n"})
	boom := errors.New("boom")
	failed := func(_ context.Context, _ []provider.Message, _ []map[string]any) (*provider.Completion, error) {
		return nil, boom
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	m, _ := RunEpisode(ctx, "python", "prompt", tb, failed, EpisodeOptions{})
	if m.StopReason != "cancelled" || m.Error != "boom" {
		t.Fatalf("cancelled: stop=%q err=%q", m.StopReason, m.Error)
	}
	m, _ = RunEpisode(context.Background(), "python", "prompt", tb, failed, EpisodeOptions{})
	if m.StopReason != "request_failed" {
		t.Fatalf("request_failed: stop=%q", m.StopReason)
	}
}

func TestScoreVectors(t *testing.T) {
	rec := &dataset.TaskRecord{
		FailToPass: []string{"a", "b"},
		PassToPass: []string{"c"},
	}
	cases := []struct {
		outcomes map[string]string
		want     ScoreResult
		cause    string
	}{
		{map[string]string{"a": "pass", "b": "pass", "c": "pass"}, ScoreResult{Resolved: true, F2PPassed: 2, F2PTotal: 2, P2PPassed: 1, P2PTotal: 1, Partial: 1}, "resolved"},
		{map[string]string{"a": "pass", "b": "fail", "c": "pass"}, ScoreResult{F2PPassed: 1, F2PTotal: 2, P2PPassed: 1, P2PTotal: 1, Partial: 0.5}, "partial(1/2)"},
		{map[string]string{"a": "pass", "b": "fail", "c": "fail"}, ScoreResult{F2PPassed: 1, F2PTotal: 2, P2PTotal: 1, Partial: 0.5, Regressions: []string{"c"}}, "regressed"},
		{map[string]string{"c": "pass"}, ScoreResult{F2PTotal: 2, P2PPassed: 1, P2PTotal: 1}, "unresolved"},
	}
	for i, c := range cases {
		got := Score(rec, c.outcomes)
		if got.Resolved != c.want.Resolved || got.F2PPassed != c.want.F2PPassed ||
			got.P2PPassed != c.want.P2PPassed || got.Partial != c.want.Partial ||
			len(got.Regressions) != len(c.want.Regressions) {
			t.Fatalf("case %d: %+v", i, got)
		}
		if cause := VerdictCause(got); cause != c.cause {
			t.Fatalf("case %d: cause %q, want %q", i, cause, c.cause)
		}
	}
}

func TestChangedFiles(t *testing.T) {
	orig := map[string]string{"m.txt": "a", "gone.txt": "b", "same.txt": "c"}
	final := map[string]string{"m.txt": "b", "same.txt": "c", "new.txt": "d"}
	got := ChangedFiles(orig, final)
	want := []string{"m.txt", "new.txt", "gone.txt"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("changed = %v", got)
	}
}

func TestParseTAPVectors(t *testing.T) {
	stdout := "TAP version 13\n1..3\nok 1 - first passes\nnot ok 2 - second breaks\nok 3 - skipped # SKIP\n# noise line\n"
	got := parseTAP(stdout, "")
	if got.Tests["first passes"] != "pass" || got.Tests["second breaks"] != "fail" || got.Tests["skipped"] != "skip" {
		t.Fatalf("tap: %+v", got.Tests)
	}
	if got := parseTAP("", "no output at all"); got.Error == "" {
		t.Fatal("empty tap not reported")
	}
}

func TestParseJSONResultVectors(t *testing.T) {
	got := parseJSONResult("junk\n###RESULT###\n"+`{"tests":{"x":"pass","y":"fail"}}`, "")
	if got.Tests["x"] != "pass" || got.Tests["y"] != "fail" {
		t.Fatalf("json result: %+v", got.Tests)
	}
	if got := parseJSONResult("no marker here", ""); got.Error == "" {
		t.Fatal("missing marker not reported")
	}
}
