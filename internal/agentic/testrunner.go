package agentic

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"llm-eval/internal/sandbox"
)

// pyTestRunner is a hidden unittest collector: it discovers the suite under
// TEST_DIR, records per-test outcomes, and prints them as JSON after a marker.
const pyTestRunner = `
import json, os, random, sys, unittest
sys.path.insert(0, os.getcwd())
random.seed(0)

class Collect(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.outcomes = {}
    def addSuccess(self, t): self.outcomes[t.id()] = "pass"
    def addFailure(self, t, e): self.outcomes[t.id()] = "fail"
    def addError(self, t, e): self.outcomes[t.id()] = "error"
    def addSkip(self, t, r): self.outcomes[t.id()] = "skip"
    def addExpectedFailure(self, t, e): self.outcomes[t.id()] = "pass"
    def addUnexpectedSuccess(self, t): self.outcomes[t.id()] = "fail"

def flatten(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            yield from flatten(t)
        else:
            yield t

out = {"tests": {}}
try:
    suite = unittest.TestLoader().discover(os.environ.get("TEST_DIR", "tests"),
                                           top_level_dir=".")
    res = Collect()
    for t in flatten(suite):
        tid = t.id()
        try:
            t.run(res)
        except Exception:
            pass
        res.outcomes.setdefault(tid, "error")
    out["tests"] = res.outcomes
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"

print("###RESULT###")
print(json.dumps(out))
`

// TestOutcome is one run of a hidden suite: per-test outcomes plus any
// harness-level failure.
type TestOutcome struct {
	Tests map[string]string
	Error string
}

// RunTestsAgainst copies the final tree and the task's hidden tests into a
// throwaway directory and runs the suite. The tests are only ever written
// into this throwaway copy, never into the tree the agent worked in, so there
// is no window in which they could have been read or edited.
func RunTestsAgainst(ctx context.Context, finalFiles, tests map[string]string, lang string,
	tc *Toolchain, workroot string, timeout time.Duration) TestOutcome {
	dest := filepath.Join(workroot, "grade-final")
	_ = os.RemoveAll(dest)
	_ = materialise(finalFiles, dest)
	_ = materialise(tests, dest)
	return runTests(ctx, lang, tc, dest, timeout)
}

func runTests(ctx context.Context, lang string, tc *Toolchain, workdir string, timeout time.Duration) TestOutcome {
	if lang == "typescript" {
		return runTSTests(ctx, tc, workdir, timeout)
	}
	return runPythonTests(ctx, tc, workdir, timeout)
}

func runPythonTests(ctx context.Context, tc *Toolchain, workdir string, timeout time.Duration) TestOutcome {
	if tc.Python == "" {
		return TestOutcome{Error: "no python interpreter available"}
	}
	if err := os.WriteFile(filepath.Join(workdir, "__run_tests.py"), []byte(pyTestRunner), 0o644); err != nil {
		return TestOutcome{Error: fmt.Sprintf("write runner: %v", err)}
	}
	r, err := sandbox.Run(ctx,
		[]string{tc.Python, "-I", "-B", "__run_tests.py"},
		sandbox.Options{
			Timeout: timeout,
			WorkDir: workdir,
			Env:     append(os.Environ(), "TEST_DIR=tests"),
		})
	if err != nil {
		return TestOutcome{Error: fmt.Sprintf("spawn: %v", err)}
	}
	if r.TimedOut {
		return TestOutcome{Error: "timeout"}
	}
	return parseJSONResult(string(r.Stdout), string(r.Stderr))
}

func runTSTests(ctx context.Context, tc *Toolchain, workdir string, timeout time.Duration) TestOutcome {
	if tc.Node == "" {
		return TestOutcome{Error: "no node interpreter available"}
	}
	var tests []string
	testRoot := filepath.Join(workdir, "tests")
	_ = filepath.Walk(testRoot, func(p string, fi os.FileInfo, err error) error {
		if err != nil || !fi.Mode().IsRegular() || filepath.Ext(p) != ".ts" {
			return nil
		}
		rel, err := filepath.Rel(workdir, p)
		if err != nil {
			return nil
		}
		tests = append(tests, filepath.ToSlash(rel))
		return nil
	})
	sort.Strings(tests)
	if len(tests) == 0 {
		return TestOutcome{Error: "no test files"}
	}
	argv := append([]string{tc.Node, "--test", "--experimental-strip-types",
		"--test-reporter=tap"}, tests...)
	r, err := sandbox.Run(ctx, argv, sandbox.Options{
		Timeout: timeout,
		WorkDir: workdir,
		Env:     os.Environ(),
	})
	if err != nil {
		return TestOutcome{Error: fmt.Sprintf("spawn: %v", err)}
	}
	if r.TimedOut {
		return TestOutcome{Error: "timeout"}
	}
	return parseTAP(string(r.Stdout), string(r.Stderr))
}

var jsonResultMarker = "###RESULT###"

func parseJSONResult(stdout, stderr string) TestOutcome {
	idx := strings.Index(stdout, jsonResultMarker)
	if idx < 0 {
		tail := stdout
		if tail == "" {
			tail = stderr
		}
		return TestOutcome{Error: "no result: " + tailText(tail)}
	}
	var out struct {
		Tests map[string]any `json:"tests"`
		Error string         `json:"error"`
	}
	if err := json.Unmarshal([]byte(stdout[idx+len(jsonResultMarker):]), &out); err != nil {
		return TestOutcome{Error: "unparseable result: " + err.Error()}
	}
	tests := map[string]string{}
	for k, v := range out.Tests {
		s := fmt.Sprint(v)
		if s == "" {
			s = "error"
		}
		tests[k] = s
	}
	return TestOutcome{Tests: tests, Error: out.Error}
}

var tapLineRe = regexp.MustCompile(`^\s*(not )?ok\s+\d+\s*-\s*(.+?)\s*$`)

func parseTAP(stdout, stderr string) TestOutcome {
	text := stdout + "\n" + stderr
	outcomes := map[string]string{}
	for _, line := range strings.Split(text, "\n") {
		m := tapLineRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		name := strings.TrimSpace(m[2])
		if idx := strings.Index(name, " # SKIP"); idx >= 0 {
			outcomes[name[:idx]] = "skip"
			continue
		}
		verdict := "pass"
		if m[1] != "" {
			verdict = "fail"
		}
		if outcomes[name] != "fail" {
			outcomes[name] = verdict
		}
	}
	if len(outcomes) == 0 {
		return TestOutcome{Error: "no TAP output: " + tailText(strings.TrimSpace(text))}
	}
	return TestOutcome{Tests: outcomes}
}

// tailText keeps the trailing 400 characters of a diagnostic.
func tailText(s string) string {
	if len(s) <= 400 {
		return s
	}
	return s[len(s)-400:]
}

// materialise writes a file map out as a real directory tree.
func materialise(files map[string]string, dest string) error {
	if err := os.MkdirAll(dest, 0o755); err != nil {
		return err
	}
	for rel, content := range files {
		p := filepath.Join(dest, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			return err
		}
	}
	return nil
}
