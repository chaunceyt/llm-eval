package grader

import (
	"strings"
	"testing"
)

func TestStripFence(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		{"```python\nprint(1)\n```", "print(1)\n"},
		{"prose\n```python\ndef f():\n    return 1\n```\ntail", "def f():\n    return 1\n"},
		{"no fence here", "no fence here"},
		{"```python\nunclosed", "```python\nunclosed"},
	}
	for _, tc := range cases {
		if got := stripFence(tc.in); got != tc.want {
			t.Errorf("stripFence(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestInferEntryPoint(t *testing.T) {
	prefix := "import math\n\ndef outer(x):\n    return x\n\ndef inner(y):\n    return y\n"
	if got := inferEntryPoint(prefix); got != "inner" {
		t.Errorf("inferEntryPoint = %q, want inner", got)
	}
	if got := inferEntryPoint("no defs"); got != "" {
		t.Errorf("inferEntryPoint(no defs) = %q, want empty", got)
	}
}

func TestCompletionCandidatesFullFunction(t *testing.T) {
	prefix := "def f(x):\n    pass\n"
	pred := "```python\ndef f(x):\n    return x\n```\n"
	cands := completionCandidates("f", prefix, "", pred)
	if len(cands) != 1 || cands[0].label != "full-function" {
		t.Fatalf("candidates = %+v, want single full-function", cands)
	}
	if want := "def f(x):\n    return x"; cands[0].program != want {
		t.Errorf("full-function program = %q, want %q", cands[0].program, want)
	}
}

func TestCompletionCandidatesReindentLadder(t *testing.T) {
	prefix := "def f(x):\n    pass\n"
	// First line unindented, remainder carrying its own offsets: the shape an
	// instruct model produces when it strips the leading indent.
	pred := "for i in x:\n        yield i\n    return None\n"
	cands := completionCandidates("f", prefix, "", pred)
	labels := make([]string, len(cands))
	for i, c := range cands {
		labels[i] = c.label
	}
	want := []string{"as-is", "first-line-reindent", "uniform-reindent"}
	if strings.Join(labels, ",") != strings.Join(want, ",") {
		t.Fatalf("labels = %v, want %v", labels, want)
	}
	if want := prefix + "    for i in x:\n        yield i\n    return None"; cands[1].program != want {
		t.Errorf("first-line-reindent program = %q, want %q", cands[1].program, want)
	}
	if want := prefix + "    for i in x:\n            yield i\n        return None"; cands[2].program != want {
		t.Errorf("uniform-reindent program = %q, want %q", cands[2].program, want)
	}
}

func TestCompletionCandidatesIndentedBody(t *testing.T) {
	prefix := "def f(x):\n    pass\n"
	pred := "    for i in x:\n        yield i\n"
	cands := completionCandidates("f", prefix, "", pred)
	if len(cands) != 1 || cands[0].label != "as-is" {
		t.Fatalf("candidates = %+v, want single as-is", cands)
	}
}

func TestCompletionCandidatesUnknownEntry(t *testing.T) {
	prefix := "def f(x):\n"
	pred := "    return x\n"
	cands := completionCandidates("", prefix, "", pred)
	if len(cands) != 1 || cands[0].label != "as-is" {
		t.Fatalf("candidates = %+v, want single as-is", cands)
	}
}

func TestCompletionCandidatesSuffix(t *testing.T) {
	prefix := "def f(x):\n"
	pred := "    return x"
	cands := completionCandidates("f", prefix, "# trailer\n", pred)
	if want := prefix + "    return x\n# trailer\n"; len(cands) != 1 || cands[0].program != want {
		t.Fatalf("candidates = %+v, want program %q", cands, want)
	}
}
