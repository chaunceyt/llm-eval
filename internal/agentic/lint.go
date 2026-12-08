package agentic

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"llm-eval/internal/sandbox"
)

// Language-specific lint bounds: the address-space cap each language's
// checker gets, matching the LangSpec limits of the original harness.
var lintMemCap = map[string]int64{
	"python":     4 * 1024 * 1024 * 1024,
	"typescript": 16 * 1024 * 1024 * 1024,
}

// Linter runs one language's linter and type checker over one workspace. It is
// the episode's only feedback channel.
type Linter struct {
	ws      *Workspace
	tc      *Toolchain
	timeout time.Duration
}

// NewLinter binds a linter to a workspace and a resolved toolchain.
func NewLinter(ws *Workspace, tc *Toolchain, timeout time.Duration) *Linter {
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	return &Linter{ws: ws, tc: tc, timeout: timeout}
}

// RunCtx lints the repository, or a relative file/directory within it, and
// returns the diagnostic text. ctx propagates cancellation; the timeout
// bounds each invocation regardless. Unavailable tooling surfaces an explicit
// error string so an episode degrades rather than hangs.
func (l *Linter) RunCtx(ctx context.Context, target string) string {
	if l.tc.Lang == "typescript" {
		return l.lintTypeScript(ctx, target)
	}
	return l.lintPython(ctx, target)
}

func (l *Linter) lintPython(ctx context.Context, target string) string {
	tgt := target
	if tgt == "" {
		tgt = "."
	}
	if l.tc.Ruff == "" || l.tc.Mypy == "" {
		return fmt.Sprintf("Error: linter unavailable: ruff present=%v mypy present=%v. Install them on PATH or under the cache root (see README); scoring is unaffected.",
			l.tc.Ruff != "", l.tc.Mypy != "")
	}
	var chunks []string
	if text, err := l.runLint(ctx, []string{l.tc.Ruff, "check", "--no-cache", "--output-format", "concise", tgt}); err != nil {
		return fmt.Sprintf("Error: ruff: %v", err)
	} else if text != "" && !strings.Contains(text, "All checks passed") {
		chunks = append(chunks, text)
	}
	if text, err := l.runLint(ctx, []string{l.tc.Mypy, "--no-color-output", "--no-error-summary",
		"--cache-dir", "/dev/null", "--ignore-missing-imports", tgt}); err != nil {
		return fmt.Sprintf("Error: mypy: %v", err)
	} else if text != "" && !strings.HasPrefix(text, "Success:") {
		chunks = append(chunks, text)
	}
	if len(chunks) == 0 {
		return "No problems found."
	}
	return strings.Join(chunks, "\n")
}

func (l *Linter) runLint(ctx context.Context, argv []string) (string, error) {
	r, err := sandbox.Run(ctx, argv, sandbox.Options{
		Timeout:     l.timeout,
		WorkDir:     l.ws.Root(),
		Env:         os.Environ(),
		MemCapBytes: lintMemCap[l.tc.Lang],
	})
	if err != nil {
		return "", err
	}
	text := strings.TrimSpace(string(r.Stdout))
	if text == "" {
		text = strings.TrimSpace(string(r.Stderr))
	}
	return text, nil
}

func (l *Linter) lintTypeScript(ctx context.Context, target string) string {
	if l.tc.Node == "" || l.tc.Tsc == "" {
		return fmt.Sprintf("Error: linter unavailable: node present=%v tsc present=%v. Install node plus typescript on PATH or under the cache root (see README); scoring is unaffected.",
			l.tc.Node != "", l.tc.Tsc != "")
	}
	root := l.ws.Root()
	var files []string
	_ = filepath.Walk(root, func(p string, fi os.FileInfo, err error) error {
		if err != nil || !fi.Mode().IsRegular() || filepath.Ext(p) != ".ts" {
			return nil
		}
		if strings.Contains(l.ws.Rel(p), "node_modules/") {
			return nil
		}
		files = append(files, l.ws.Rel(p))
		return nil
	})
	if target != "" && target != "." {
		t, err := filepath.Abs(filepath.Join(root, target))
		if err == nil {
			t = filepath.Clean(t)
			var keep []string
			for _, f := range files {
				fp := filepath.Clean(filepath.Join(root, f))
				if fp == t || hasParent(fp, t) {
					keep = append(keep, f)
				}
			}
			files = keep
		}
	}
	if len(files) == 0 {
		return "No TypeScript files to check."
	}
	argv := []string{l.tc.Node, l.tc.Tsc,
		"--noEmit", "--strict", "--target", "es2022",
		"--module", "esnext", "--moduleResolution", "bundler",
		"--allowImportingTsExtensions"}
	argv = append(argv, files...)
	r, err := sandbox.Run(ctx, argv, sandbox.Options{
		Timeout:     l.timeout,
		WorkDir:     root,
		Env:         os.Environ(),
		MemCapBytes: lintMemCap["typescript"],
	})
	if err != nil {
		return fmt.Sprintf("Error: tsc: %v", err)
	}
	out := strings.TrimSpace(string(r.Stdout) + string(r.Stderr))
	if out == "" {
		return "No problems found."
	}
	return out
}
