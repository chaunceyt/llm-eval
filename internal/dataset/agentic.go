package dataset

import (
	"encoding/json"
	"fmt"
	"sort"
)

// TaskRecord is one agentic task: a small repository with a planted defect,
// the instruction describing the defect, and a hidden test suite that grades
// the outcome. Files, tests, and gold are relative-path-to-content maps;
// fail_to_pass and pass_to_pass name the tests that should flip from failing
// to passing and the tests that must keep passing. They are derived when the
// corpus is built (by running the tests against the defective and the
// reference-fixed trees) and shipped as data, never computed at runtime.
type TaskRecord struct {
	TaskID      string            `json:"task_id"`
	Lang        string            `json:"lang"`
	Category    string            `json:"category"`
	Difficulty  int               `json:"difficulty"`
	Instruction string            `json:"instruction"`
	Files       map[string]string `json:"files"`
	Tests       map[string]string `json:"tests"`
	Gold        map[string]string `json:"gold"`
	FailToPass  []string          `json:"fail_to_pass"`
	PassToPass  []string          `json:"pass_to_pass"`
}

// AgenticDataset marks suites whose tasks drive multi-turn episodes rather
// than single-shot completions.
type AgenticDataset interface {
	Dataset
	// AgenticAt returns the full task record for question i.
	AgenticAt(i int) *TaskRecord
}

var agenticLangs = map[string]bool{"python": true, "typescript": true}

// NewAgentic loads an agentic suite from a local export (JSON array, JSON
// Lines, or Parquet). Parquet exports serve flat schemas and list-valued name
// columns (fail_to_pass/pass_to_pass); struct-typed map columns remain
// JSON/JSONL-only. When lang is non-empty, records of other languages are
// dropped.
func NewAgentic(source, lang string) (Dataset, error) {
	if lang != "" && !agenticLangs[lang] {
		return nil, fmt.Errorf("agentic: unknown language %q", lang)
	}
	rows, err := LoadRows(source)
	if err != nil {
		return nil, fmt.Errorf("agentic: %w", err)
	}
	ds := &agenticSuite{typeKey: "agentic"}
	for i, rec := range rows {
		rec, err := parseTaskRecord(rec, i)
		if err != nil {
			return nil, err
		}
		if lang != "" && rec.Lang != lang {
			continue
		}
		expected, err := json.Marshal(map[string]any{
			"task_id": rec.TaskID,
			"index":   len(ds.records),
		})
		if err != nil {
			return nil, fmt.Errorf("agentic: record %d: marshal expected: %w", i, err)
		}
		ds.records = append(ds.records, rec)
		ds.expecteds = append(ds.expecteds, string(expected))
		ds.questions = append(ds.questions, rec.Instruction)
	}
	if len(ds.records) == 0 {
		return nil, fmt.Errorf("agentic: no tasks in %s", source)
	}
	return ds, nil
}

func parseTaskRecord(rec map[string]any, i int) (*TaskRecord, error) {
	t := &TaskRecord{
		TaskID:     asText(rec["task_id"]),
		Lang:       asText(rec["lang"]),
		Category:   asText(rec["category"]),
		Difficulty: 3,
	}
	if d, ok := rec["difficulty"].(float64); ok {
		t.Difficulty = int(d)
	}
	t.Instruction = asText(rec["instruction"])
	var err error
	if t.Files, err = parseContentMap(rec["files"]); err != nil {
		return nil, fmt.Errorf("agentic: record %d: files: %w", i, err)
	}
	if t.Tests, err = parseContentMap(rec["tests"]); err != nil {
		return nil, fmt.Errorf("agentic: record %d: tests: %w", i, err)
	}
	if t.Gold, err = parseContentMap(rec["gold"]); err != nil {
		return nil, fmt.Errorf("agentic: record %d: gold: %w", i, err)
	}
	if t.FailToPass, err = parseNameList(rec["fail_to_pass"]); err != nil {
		return nil, fmt.Errorf("agentic: record %d: fail_to_pass: %w", i, err)
	}
	if t.PassToPass, err = parseNameList(rec["pass_to_pass"]); err != nil {
		return nil, fmt.Errorf("agentic: record %d: pass_to_pass: %w", i, err)
	}
	if t.TaskID == "" {
		t.TaskID = fmt.Sprintf("task_%03d", i)
	}
	if !agenticLangs[t.Lang] {
		return nil, fmt.Errorf("agentic: record %d: unsupported lang %q", i, t.Lang)
	}
	if t.Instruction == "" {
		return nil, fmt.Errorf("agentic: record %d has no instruction", i)
	}
	if len(t.Files) == 0 {
		return nil, fmt.Errorf("agentic: record %d has no repository files", i)
	}
	if len(t.Tests) == 0 {
		return nil, fmt.Errorf("agentic: record %d has no tests", i)
	}
	if len(t.FailToPass) == 0 {
		// A task whose defect no test exercises is unusable: reject it rather
		// than ship it, as the corpus build does.
		return nil, fmt.Errorf("agentic: record %d exercises no failing test", i)
	}
	return t, nil
}

// parseContentMap accepts a path-to-content map either already decoded or
// JSON-encoded as a string.
func parseContentMap(v any) (map[string]string, error) {
	var obj map[string]any
	switch m := v.(type) {
	case nil:
		obj = nil
	case map[string]any:
		obj = m
	case string:
		if m == "" {
			return nil, nil
		}
		if err := json.Unmarshal([]byte(m), &obj); err != nil {
			return nil, fmt.Errorf("not a JSON object: %v", err)
		}
	default:
		return nil, fmt.Errorf("unsupported shape")
	}
	if obj == nil {
		return nil, nil
	}
	out := make(map[string]string, len(obj))
	for k, val := range obj {
		out[k] = asText(val)
	}
	return out, nil
}

// parseNameList accepts a list of test names either already decoded or
// JSON-encoded as a string.
func parseNameList(v any) ([]string, error) {
	var arr []any
	switch l := v.(type) {
	case nil:
		arr = nil
	case []any:
		arr = l
	case string:
		if l == "" {
			return nil, nil
		}
		if err := json.Unmarshal([]byte(l), &arr); err != nil {
			return nil, fmt.Errorf("not a JSON array: %v", err)
		}
	default:
		return nil, fmt.Errorf("unsupported shape")
	}
	out := make([]string, 0, len(arr))
	for _, e := range arr {
		if s := asText(e); s != "" {
			out = append(out, s)
		}
	}
	return out, nil
}

type agenticSuite struct {
	typeKey   string
	records   []*TaskRecord
	expecteds []string
	questions []string
}

func (a *agenticSuite) Type() string { return a.typeKey }
func (a *agenticSuite) Len() int     { return len(a.records) }

func (a *agenticSuite) AgenticAt(i int) *TaskRecord { return a.records[i] }

func (a *agenticSuite) ExpectedAt(i int) string { return a.expecteds[i] }

func (a *agenticSuite) QuestionTextAt(i int) string { return a.questions[i] }

// PromptAt renders the model-facing opening prompt: a compact overview of the
// repository tree followed by the instruction.
func (a *agenticSuite) PromptAt(i int) string {
	return RepoPrompt(a.records[i])
}

// RepoPrompt frames the task: what the repository contains, then the request.
func RepoPrompt(t *TaskRecord) string {
	var lines []string
	for _, rel := range sortedKeys(t.Files) {
		n := countLines(t.Files[rel])
		lines = append(lines, fmt.Sprintf("  %s (%d lines)", rel, n))
	}
	return "Repository files:\n" + joinStrings(lines, "\n") + "\n\nTask:\n" + t.Instruction
}

func sortedKeys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func countLines(s string) int {
	n := 1
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			n++
		}
	}
	return n
}
