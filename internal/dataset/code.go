package dataset

import (
	"encoding/json"
	"fmt"
)

// CodeSuiteHarness is the gold value a code-completion suite grades against:
// the program surrounding the blank, plus the tests that validate a
// completion. It is serialized as JSON into each task's expected field.
type CodeSuiteHarness struct {
	TaskID     string     `json:"task_id"`
	EntryPoint string     `json:"entry_point,omitempty"`
	Prefix     string     `json:"prefix"`
	Suffix     string     `json:"suffix"`
	Tests      []CodeTest `json:"tests"`
	NTests     int        `json:"n_tests"`
}

// CodeTest is one validation snippet appended after a completed program.
type CodeTest struct {
	Name string `json:"name"`
	Code string `json:"code"`
}

// codeTemplate frames the completion request. It asks for the completed
// function inside a fenced block so the response can be extracted and
// normalized before assembly; a completion model that ignores the framing and
// simply continues the prefix degrades to a plain-body output, which the
// assembly ladder still handles.
const codeTemplate = "Complete the Python function below so that it correctly implements the behavior described in its docstring.\n\n" +
	"Return the complete function only, including its signature and any required imports, inside a single ```python code block. Do not include explanations or test cases.\n\n" +
	"```python\n" +
	"{prefix}\n" +
	"{suffix}\n"

type codeSuite struct {
	typeKey   string
	taskIDs   []string
	prefixes  []string
	suffixes  []string
	questions []string
	harnesses []string
}

func newCodeSuite(typeKey, source string) (Dataset, error) {
	rows, err := LoadRows(source)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", typeKey, err)
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("%s: no questions in %s", typeKey, source)
	}
	cs := &codeSuite{typeKey: typeKey}
	for i, rec := range rows {
		taskID := asText(rec["task_id"])
		if taskID == "" {
			taskID = fmt.Sprintf("task_%03d", i)
		}
		prefix := questionField(rec, []string{"prefix", "prompt", "skeleton"})
		if prefix == "" {
			return nil, fmt.Errorf("%s: record %d has no prefix code", typeKey, i)
		}
		suffix := asText(rec["suffix"])
		entry := asText(rec["entry_point"])
		tests, err := parseCodeTests(rec)
		if err != nil {
			return nil, fmt.Errorf("%s: record %d: %w", typeKey, i, err)
		}
		if len(tests) == 0 {
			return nil, fmt.Errorf("%s: record %d has no tests", typeKey, i)
		}
		h := CodeSuiteHarness{
			TaskID:     taskID,
			EntryPoint: entry,
			Prefix:     prefix,
			Suffix:     suffix,
			Tests:      tests,
			NTests:     len(tests),
		}
		raw, err := json.Marshal(h)
		if err != nil {
			return nil, fmt.Errorf("%s: record %d: marshal harness: %w", typeKey, i, err)
		}
		q := questionField(rec, []string{"description", "question"})
		if q == "" {
			q = taskID
		}
		cs.taskIDs = append(cs.taskIDs, taskID)
		cs.prefixes = append(cs.prefixes, prefix)
		cs.suffixes = append(cs.suffixes, suffix)
		cs.questions = append(cs.questions, q)
		cs.harnesses = append(cs.harnesses, string(raw))
	}
	return cs, nil
}

// NewHumanEval loads the HumanEval suite from a local export.
func NewHumanEval(source string) (Dataset, error) {
	return newCodeSuite("humaneval", source)
}

// NewClassEval loads the ClassEval suite from a local export.
func NewClassEval(source string) (Dataset, error) {
	return newCodeSuite("classeval", source)
}

func (c *codeSuite) Type() string { return c.typeKey }
func (c *codeSuite) Len() int     { return len(c.harnesses) }

func (c *codeSuite) QuestionTextAt(i int) string { return c.questions[i] }

func (c *codeSuite) ExpectedAt(i int) string { return c.harnesses[i] }

func (c *codeSuite) PromptAt(i int) string {
	return RenderTemplate(codeTemplate, map[string]string{
		"prefix": c.prefixes[i],
		"suffix": c.suffixes[i],
	})
}

// parseCodeTests accepts either a single test-code string under "test" or an
// array under "tests" of strings or {name, code} objects.
func parseCodeTests(rec map[string]any) ([]CodeTest, error) {
	if arr, ok := rec["tests"].([]any); ok {
		out := make([]CodeTest, 0, len(arr))
		for j, e := range arr {
			switch v := e.(type) {
			case string:
				out = append(out, CodeTest{Name: fmt.Sprintf("test_%d", j), Code: v})
			case map[string]any:
				code := asText(v["code"])
				if code == "" {
					return nil, fmt.Errorf("tests[%d] has no code", j)
				}
				name := asText(v["name"])
				if name == "" {
					name = fmt.Sprintf("test_%d", j)
				}
				out = append(out, CodeTest{Name: name, Code: code})
			default:
				return nil, fmt.Errorf("tests[%d] has unsupported shape", j)
			}
		}
		return out, nil
	}
	if s := asText(rec["test"]); s != "" {
		return []CodeTest{{Name: "test", Code: s}}, nil
	}
	return nil, nil
}
