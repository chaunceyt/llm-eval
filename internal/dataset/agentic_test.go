package dataset

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func agentRecord(mutate func(map[string]any)) map[string]any {
	rec := map[string]any{
		"task_id":      "t0",
		"lang":         "python",
		"instruction":  "fix the thing",
		"files":        map[string]any{"a.py": "x"},
		"tests":        map[string]any{"tests/t.py": "y"},
		"fail_to_pass": []any{"tests.t.X.test_a"},
		"pass_to_pass": []any{},
	}
	if mutate != nil {
		mutate(rec)
	}
	return rec
}

func writeRows(t *testing.T, rows ...map[string]any) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "rows.jsonl")
	var b strings.Builder
	for _, r := range rows {
		bb, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		b.Write(bb)
		b.WriteByte('\n')
	}
	if err := os.WriteFile(p, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestAgenticLoadVectors(t *testing.T) {
	src := writeRows(t, agentRecord(nil))
	ds, err := NewAgentic(src, "")
	if err != nil {
		t.Fatal(err)
	}
	ad, ok := ds.(AgenticDataset)
	if !ok {
		t.Fatal("dataset does not implement AgenticDataset")
	}
	if ds.Len() != 1 || ad.AgenticAt(0).Lang != "python" {
		t.Fatalf("len=%d lang=%q", ds.Len(), ad.AgenticAt(0).Lang)
	}

	// ExpectedAt is the compact shape only.
	var compact map[string]any
	if err := json.Unmarshal([]byte(ds.ExpectedAt(0)), &compact); err != nil {
		t.Fatal(err)
	}
	if _, ok := compact["task_id"]; !ok || compact["index"] != float64(0) {
		t.Fatalf("compact expected: %v", compact)
	}
	if _, extra := compact["files"]; extra {
		t.Fatal("compact expected leaked a full record field")
	}

	if got := ds.QuestionTextAt(0); got != "fix the thing" {
		t.Fatalf("question: %q", got)
	}
	if got := ds.PromptAt(0); !strings.Contains(got, "Repository files") || !strings.Contains(got, "fix the thing") {
		t.Fatalf("prompt: %q", got)
	}
}

func TestAgenticTolerantShapes(t *testing.T) {
	src := writeRows(t, agentRecord(func(r map[string]any) {
		r["files"] = `{"a.py": "x"}`
		r["fail_to_pass"] = `["tests.t.X.test_a"]`
	}))
	if _, err := NewAgentic(src, ""); err != nil {
		t.Fatalf("JSON-string-encoded maps/lists: %v", err)
	}
}

func TestAgenticLangFilter(t *testing.T) {
	py := agentRecord(nil)
	ts := agentRecord(func(r map[string]any) {
		r["task_id"] = "t1"
		r["lang"] = "typescript"
	})
	src := writeRows(t, py, ts)

	for lang, want := range map[string]string{"python": "python", "typescript": "typescript", "": ""} {
		ds, err := NewAgentic(src, lang)
		if err != nil {
			t.Fatalf("lang %q: %v", lang, err)
		}
		ad := ds.(AgenticDataset)
		if lang == "" {
			if ds.Len() != 2 {
				t.Fatalf("unfiltered len=%d", ds.Len())
			}
			continue
		}
		if ds.Len() != 1 || ad.AgenticAt(0).Lang != want {
			t.Fatalf("lang %q: len=%d lang=%q", lang, ds.Len(), ad.AgenticAt(0).Lang)
		}
	}
	if _, err := NewAgentic(src, "rust"); err == nil {
		t.Fatal("unknown language accepted")
	}
}

func TestAgenticRejections(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"empty fail_to_pass", func(r map[string]any) { r["fail_to_pass"] = []any{} }, "failing test"},
		{"unsupported lang", func(r map[string]any) { r["lang"] = "rust" }, "unsupported lang"},
		{"missing instruction", func(r map[string]any) { delete(r, "instruction") }, "no instruction"},
		{"missing files", func(r map[string]any) { r["files"] = map[string]any{} }, "no repository files"},
		{"missing tests", func(r map[string]any) { delete(r, "tests") }, "no tests"},
		{"bad map shape", func(r map[string]any) { r["files"] = []any{"x"} }, "files"},
	}
	for _, c := range cases {
		src := writeRows(t, agentRecord(c.mutate))
		if _, err := NewAgentic(src, ""); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%s: err=%v", c.name, err)
		}
	}
	empty := filepath.Join(t.TempDir(), "empty.jsonl")
	if err := os.WriteFile(empty, []byte(""), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := NewAgentic(empty, ""); err == nil {
		t.Fatal("empty suite accepted")
	}
}
