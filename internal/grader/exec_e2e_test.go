package grader

import (
	"encoding/json"
	"os/exec"
	"testing"
	"time"

	"llm-eval/internal/dataset"
)

const e2ePrefix = `from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each
    other than the given threshold.
    """
`

const e2eTest = `

def check(candidate):
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False
    assert candidate([1.1, 2.2, 3.1, 4.1, 5.1], 0.5) == False
`

const e2eBody = "    for idx, elem in enumerate(numbers):\n" +
	"        for idx2, elem2 in enumerate(numbers):\n" +
	"            if idx != idx2 and abs(elem - elem2) < threshold:\n" +
	"                return True\n" +
	"    return False\n"

func e2eGold(t *testing.T) string {
	t.Helper()
	raw, err := json.Marshal(dataset.CodeSuiteHarness{
		TaskID: "HumanEval/0",
		Prefix: e2ePrefix,
		Tests:  []dataset.CodeTest{{Name: "test", Code: e2eTest}},
		NTests: 1,
	})
	if err != nil {
		t.Fatalf("marshal harness: %v", err)
	}
	return string(raw)
}

func e2eGrader(t *testing.T) *ExecGrader {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skipf("python3 unavailable: %v", err)
	}
	return NewExec("python3", 30*time.Second, 0, 0, 0)
}

// TestExecGradeEndToEnd replays the completion shapes observed in the wild
// through the full grading path: splice normalization, syntax-check ladder,
// and sandboxed test execution.
func TestExecGradeEndToEnd(t *testing.T) {
	g := e2eGrader(t)
	gold := e2eGold(t)

	cases := []struct {
		name         string
		pred         string
		wantCorrect  bool
		wantAssembly string
		wantStatus   string
	}{
		{
			name:         "clean indented body",
			pred:         e2eBody,
			wantCorrect:  true,
			wantAssembly: "as-is",
		},
		{
			name: "first-line indentation stripped",
			pred: "for idx, elem in enumerate(numbers):\n" +
				"        for idx2, elem2 in enumerate(numbers):\n" +
				"            if idx != idx2 and abs(elem - elem2) < threshold:\n" +
				"                return True\n" +
				"    return False\n",
			wantCorrect:  true,
			wantAssembly: "first-line-reindent",
		},
		{
			name:         "fenced full function",
			pred:         "```python\n" + e2ePrefix + e2eBody + "```\n",
			wantCorrect:  true,
			wantAssembly: "full-function",
		},
		{
			name:         "wrong answer",
			pred:         "    return True\n",
			wantCorrect:  false,
			wantAssembly: "as-is",
			wantStatus:   "test_failure",
		},
		{
			name:        "unparseable completion",
			pred:        "    this is not python (((\n",
			wantCorrect: false,
			wantStatus:  "syntax_error",
		},
	}
	for _, tc := range cases {
		res := g.Grade(gold, tc.pred)
		if res.Correct != tc.wantCorrect {
			t.Errorf("%s: correct = %v, want %v (detail %+v)", tc.name, res.Correct, tc.wantCorrect, res.Detail)
			continue
		}
		if tc.wantAssembly != "" && detailString(res.Detail, "assembly") != tc.wantAssembly {
			t.Errorf("%s: assembly = %q, want %q", tc.name, detailString(res.Detail, "assembly"), tc.wantAssembly)
		}
		if tc.wantStatus != "" && detailString(res.Detail, "status") != tc.wantStatus {
			t.Errorf("%s: status = %q, want %q (detail %+v)", tc.name, detailString(res.Detail, "status"), tc.wantStatus, res.Detail)
		}
	}
}

func detailString(m map[string]any, k string) string {
	s, _ := m[k].(string)
	return s
}
