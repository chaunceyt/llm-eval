package grader

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"llm-eval/internal/dataset"
	"llm-eval/internal/sandbox"
)

// ExecGrader scores a code completion by assembling the full program around
// the blank and running each of the suite's tests against it in the sandbox.
// A completion is correct only when every test exits cleanly.
type ExecGrader struct {
	interpreter string
	timeout     time.Duration
	cpuSec      int
	memCapBytes int64
	fsCapBytes  int64
}

// NewExec builds an exec grader. Zero-valued caps leave the corresponding
// resource uncapped.
func NewExec(interpreter string, timeout time.Duration, cpuSec int, memCapBytes, fsCapBytes int64) *ExecGrader {
	if interpreter == "" {
		interpreter = "python3"
	}
	return &ExecGrader{
		interpreter: interpreter,
		timeout:     timeout,
		cpuSec:      cpuSec,
		memCapBytes: memCapBytes,
		fsCapBytes:  fsCapBytes,
	}
}

func (g *ExecGrader) Type() string { return "exec" }

func (g *ExecGrader) Grade(gold, pred string) Result {
	var h dataset.CodeSuiteHarness
	if err := json.Unmarshal([]byte(gold), &h); err != nil {
		return Result{Correct: false, Detail: map[string]any{
			"status": "bad_harness",
			"reason": fmt.Sprintf("expected is not a code harness: %v", err),
		}}
	}
	if len(h.Tests) == 0 {
		return Result{Correct: false, Detail: map[string]any{
			"status":       "no_tests",
			"reason":       "harness carries no tests",
			"tests_total":  0,
			"tests_passed": 0,
		}}
	}

	tmp, err := os.MkdirTemp("", "lge-exec-")
	if err != nil {
		return Result{Correct: false, Detail: map[string]any{
			"status": "exec_error",
			"reason": fmt.Sprintf("workdir: %v", err),
		}}
	}
	defer os.RemoveAll(tmp)

	// Completions arrive in several shapes (fenced, signature-bearing, with
	// stripped or shifted indentation). Splice each candidate way and keep the
	// first that parses; the literal splice comes first so a well-formed
	// completion is graded exactly as written.
	entry := h.EntryPoint
	if entry == "" {
		entry = inferEntryPoint(h.Prefix)
	}
	var program, assembly string
	var syntaxDiag string
	for _, cand := range completionCandidates(entry, h.Prefix, h.Suffix, pred) {
		if valid, diag := g.syntaxCheck(tmp, cand.program); valid {
			program, assembly = cand.program, cand.label
			break
		} else {
			syntaxDiag = diag
		}
	}
	if program == "" {
		return Result{Correct: false, Detail: map[string]any{
			"task_id":      h.TaskID,
			"status":       "syntax_error",
			"reason":       "no splice assembles into valid Python: " + syntaxDiag,
			"tests_total":  len(h.Tests),
			"tests_passed": 0,
		}}
	}

	passed := 0
	var failStatus, failReason string
	for i, ts := range h.Tests {
		script := program + "\n" + ts.Code
		// OpenAI-style tests define check(candidate) without invoking it;
		// append the invocation so the assertions actually run. Snippets that
		// already invoke check re-run idempotent assertions (harmless); bare
		// assert-style snippets carry no check to invoke and run as written.
		if entry != "" && checkDefRe.MatchString(ts.Code) {
			script += fmt.Sprintf("\ncheck(%s)\n", entry)
		}
		path := filepath.Join(tmp, fmt.Sprintf("test_%02d", i))
		if err := os.WriteFile(path, []byte(script), 0o644); err != nil {
			return Result{Correct: false, Detail: map[string]any{
				"status":       "exec_error",
				"reason":       fmt.Sprintf("write test script: %v", err),
				"tests_total":  len(h.Tests),
				"tests_passed": passed,
			}}
		}
		opts := sandbox.Options{
			Timeout:     g.timeout,
			WorkDir:     tmp,
			Env:         os.Environ(),
			MemCapBytes: g.memCapBytes,
			CPUSec:      g.cpuSec,
			FSCapBytes:  g.fsCapBytes,
		}
		res, err := sandbox.Run(context.Background(), []string{g.interpreter, path}, opts)
		if err != nil {
			if failStatus == "" {
				failStatus, failReason = "exec_error", fmt.Sprintf("test %s: %v", ts.Name, err)
			}
			continue
		}
		switch {
		case res.TimedOut:
			if failStatus == "" {
				failStatus = "timeout"
				failReason = fmt.Sprintf("test %s exceeded %s", ts.Name, g.timeout)
			}
		case res.ExitCode == 0:
			passed++
		default:
			if failStatus == "" {
				failStatus = "test_failure"
				failReason = fmt.Sprintf("test %s exited %d: %s", ts.Name, res.ExitCode, stderrTail(res.Stderr))
			}
		}
	}

	detail := map[string]any{
		"task_id":      h.TaskID,
		"assembly":     assembly,
		"tests_total":  len(h.Tests),
		"tests_passed": passed,
	}
	if passed < len(h.Tests) {
		detail["status"] = failStatus
		detail["reason"] = failReason
	}
	return Result{
		Correct: passed == len(h.Tests),
		Detail:  detail,
	}
}

// completionCandidate is one way of splicing a completion around the blank,
// tried in order until one assembles into valid Python.
type completionCandidate struct {
	label   string
	program string
}

// completionCandidates orders the splice strategies for one completion. The
// literal splice comes first; the re-indents follow because instruct models
// routinely emit completed bodies with their leading indentation stripped or
// shifted, which breaks the assembled program.
func completionCandidates(entry, prefix, suffix, pred string) []completionCandidate {
	code := strings.TrimRight(stripFence(pred), "\n")
	if entry != "" && signatureRe(entry).MatchString(code) {
		// The response carries the whole function, which subsumes prefix and
		// suffix; the response stands alone.
		return []completionCandidate{{label: "full-function", program: code}}
	}
	base := prefix
	if !strings.HasSuffix(base, "\n") && code != "" {
		base += "\n"
	}
	splice := func(lines []string) string {
		out := base + strings.Join(lines, "\n")
		if suffix != "" {
			out += "\n" + suffix
		}
		return out
	}
	out := []completionCandidate{{label: "as-is", program: splice(strings.Split(code, "\n"))}}
	lines := strings.Split(code, "\n")
	first := -1
	for i, l := range lines {
		if strings.TrimRight(l, " \t") != "" {
			first = i
			break
		}
	}
	if first >= 0 && !strings.HasPrefix(lines[first], " ") && !strings.HasPrefix(lines[first], "\t") {
		shifted := make([]string, len(lines))
		copy(shifted, lines)
		shifted[first] = "    " + lines[first]
		out = append(out, completionCandidate{label: "first-line-reindent", program: splice(shifted)})
		uniform := make([]string, len(lines))
		for i, l := range lines {
			if l == "" {
				uniform[i] = l
			} else {
				uniform[i] = "    " + l
			}
		}
		out = append(out, completionCandidate{label: "uniform-reindent", program: splice(uniform)})
	}
	seen := map[string]bool{}
	uniq := make([]completionCandidate, 0, len(out))
	for _, c := range out {
		if !seen[c.program] {
			seen[c.program] = true
			uniq = append(uniq, c)
		}
	}
	return uniq
}

var fenceRe = regexp.MustCompile("(?s)```(?:python)?\\n(.*?)```")

// stripFence returns the first fenced code block's content when present,
// otherwise the response unchanged.
func stripFence(s string) string {
	if m := fenceRe.FindStringSubmatch(s); m != nil {
		return m[1]
	}
	return s
}

var defRe = regexp.MustCompile(`(?m)^[ \t]*def[ \t]+([A-Za-z_][A-Za-z0-9_]*)`)

// signatureRe matches a definition of the entry-point function as a whole
// identifier, so longer names sharing a prefix do not trigger it.
func signatureRe(entry string) *regexp.Regexp {
	return regexp.MustCompile(`(?m)^[ \t]*def[ \t]+` + regexp.QuoteMeta(entry) + `[ \t]*\(`)
}

// checkDefRe detects test snippets that define the check(candidate) harness.
var checkDefRe = regexp.MustCompile(`(?m)^[ \t]*def[ \t]+check[ \t]*\(`)

// inferEntryPoint recovers the completed function's name from the last def in
// the prefix, for exports that omit an explicit entry point.
func inferEntryPoint(prefix string) string {
	ms := defRe.FindAllStringSubmatch(prefix, -1)
	if len(ms) == 0 {
		return ""
	}
	return ms[len(ms)-1][1]
}

// syntaxCheckExpr compiles one file; nonzero exit marks a syntax error.
const syntaxCheckExpr = `import sys
compile(open(sys.argv[1]).read(), "<candidate>", "exec")`

// syntaxCheck compiles one candidate program in the sandbox and reports
// whether it parses, with the interpreter's diagnosis on failure.
func (g *ExecGrader) syntaxCheck(dir, program string) (bool, string) {
	path := filepath.Join(dir, "candidate_check")
	if err := os.WriteFile(path, []byte(program), 0o644); err != nil {
		return false, fmt.Sprintf("write candidate: %v", err)
	}
	res, err := sandbox.Run(context.Background(), []string{g.interpreter, "-c", syntaxCheckExpr, path}, sandbox.Options{
		Timeout: g.timeout,
		WorkDir: dir,
		Env:     os.Environ(),
	})
	if err != nil {
		return false, fmt.Sprintf("candidate check: %v", err)
	}
	if res.ExitCode == 0 {
		return true, ""
	}
	return false, stderrTail(res.Stderr)
}

// stderrTail keeps the final run of stderr, where interpreters put the cause.
func stderrTail(b []byte) string {
	s := string(b)
	if len(s) > 300 {
		s = s[len(s)-300:]
	}
	s = strings.TrimRight(s, "\n")
	if s == "" {
		s = "(no stderr)"
	}
	return s
}
