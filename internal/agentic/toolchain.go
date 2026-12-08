package agentic

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

func contextTimeout(d time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), d)
}

// ToolchainConfig controls resolution of a language's lint and test tooling.
type ToolchainConfig struct {
	// CacheRoot holds cached toolchains. Empty means $LLAMA_EVAL_CACHE, else
	// ~/.cache/llm-eval.
	CacheRoot string
	// PythonBin is an explicit directory holding python/ruff/mypy, as a venv's
	// bin directory would. It wins over every other location.
	PythonBin string
	// Node overrides the node binary (default: node on PATH).
	Node string
	// Provision enables best-effort cached installation when tools are
	// missing. It is skipped silently when the installer is unavailable or the
	// network is down; lint and tests then surface explicit errors.
	Provision bool
}

// Toolchain is the resolved location of one language's tools. Empty
// components are unavailable; callers surface explicit errors.
type Toolchain struct {
	Lang   string
	Python string
	Ruff   string
	Mypy   string
	Node   string
	Tsc    string
	Note   string
}

const (
	pythonProvisionTimeout = 180 * time.Second
	tsProvisionTimeout     = 180 * time.Second
)

// ResolveToolchain locates (and, best-effort, provisions) the tooling one
// language's lint and tests need. It is meant to be called once per language,
// serially, before workers start, so parallel episodes never race into the
// cache.
func ResolveToolchain(lang string, cfg ToolchainConfig) *Toolchain {
	root := cfg.CacheRoot
	if root == "" {
		if env := os.Getenv("LLAMA_EVAL_CACHE"); env != "" {
			root = env
		} else if home, err := os.UserHomeDir(); err == nil {
			root = filepath.Join(home, ".cache", "llm-eval")
		}
	}
	tc := &Toolchain{Lang: lang}
	var notes []string
	switch lang {
	case "python":
		resolvePython(tc, cfg, root, &notes)
	default:
		resolveTypeScript(tc, cfg, root, &notes)
	}
	if len(notes) > 0 {
		tc.Note = strings.Join(notes, "; ")
	}
	return tc
}

func resolvePython(tc *Toolchain, cfg ToolchainConfig, root string, notes *[]string) {
	dirs := []string{cfg.PythonBin, filepath.Join(root, "agentic-python", "bin")}
	tc.Python = locate("python", dirs)
	if tc.Python == "" {
		tc.Python = locate("python3", dirs)
	}
	if tc.Python == "" {
		tc.Python = "python3"
		*notes = append(*notes, "python interpreter not found; defaulting to python3")
	}
	tc.Ruff = locate("ruff", dirs)
	tc.Mypy = locate("mypy", dirs)
	if (tc.Ruff == "" || tc.Mypy == "") && cfg.Provision {
		if _, err := exec.LookPath("uv"); err == nil {
			provisionPython(root, notes)
			tc.Ruff = locate("ruff", dirs)
			tc.Mypy = locate("mypy", dirs)
		}
	}
	if tc.Ruff == "" || tc.Mypy == "" {
		*notes = append(*notes, "ruff/mypy unavailable (lint will report explicit errors)")
	}
}

func resolveTypeScript(tc *Toolchain, cfg ToolchainConfig, root string, notes *[]string) {
	if cfg.Node != "" {
		if p, err := exec.LookPath(cfg.Node); err == nil {
			tc.Node = p
		} else {
			tc.Node = cfg.Node
		}
	} else if p, err := exec.LookPath("node"); err == nil {
		tc.Node = p
	}
	tscCached := filepath.Join(root, "agentic-node", "node_modules", "typescript", "bin", "tsc")
	if isFile(tscCached) {
		tc.Tsc = tscCached
	} else if p, err := exec.LookPath("tsc"); err == nil {
		tc.Tsc = p
	}
	if tc.Tsc == "" && tc.Node != "" && cfg.Provision {
		if _, err := exec.LookPath("npm"); err == nil {
			if err := runProvision(
				[]string{"npm", "install", "--silent", "--no-audit", "--no-fund",
					"--prefix", filepath.Join(root, "agentic-node"), "typescript@5.9.3"},
				tsProvisionTimeout, notes,
			); err == nil {
				if isFile(tscCached) {
					tc.Tsc = tscCached
				}
			}
		}
	}
	if tc.Node == "" || tc.Tsc == "" {
		*notes = append(*notes, "node/typescript unavailable (lint will report explicit errors)")
	}
}

// provisionPython builds a cached uv-managed environment pinned to the
// language's linter versions. Best-effort: failures land in notes.
func provisionPython(root string, notes *[]string) {
	venv := filepath.Join(root, "agentic-python")
	bin := filepath.Join(venv, "bin")
	if isFile(filepath.Join(bin, "ruff")) && isFile(filepath.Join(bin, "mypy")) {
		return
	}
	_ = os.MkdirAll(filepath.Dir(venv), 0o755)
	if _, err := os.Stat(venv); err == nil {
		// A half-created environment from an earlier failed attempt defeats
		// recreation (uv refuses an existing directory); clear it.
		_ = os.RemoveAll(venv)
	}
	if err := runProvision([]string{"uv", "venv", venv}, pythonProvisionTimeout, notes); err != nil {
		return
	}
	if err := runProvision(
		[]string{"uv", "pip", "install", "--python", filepath.Join(bin, "python"),
			"ruff==0.14.2", "mypy==1.18.2"},
		pythonProvisionTimeout, notes,
	); err != nil {
		*notes = append(*notes, fmt.Sprintf("provisioning failed: %v", err))
	}
}

// runProvision runs one provisioning step and reports failure tails.
func runProvision(argv []string, timeout time.Duration, notes *[]string) error {
	ctx, cancel := contextTimeout(timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		tail := strings.TrimSpace(string(out))
		if len(tail) > 300 {
			tail = tail[len(tail)-300:]
		}
		if tail != "" {
			*notes = append(*notes, fmt.Sprintf("%s: %s", argv[0], tail))
		}
		return err
	}
	return nil
}

// locate finds an executable in the given directories, then on PATH.
func locate(name string, dirs []string) string {
	for _, d := range dirs {
		if d == "" {
			continue
		}
		p := filepath.Join(d, name)
		if fi, err := os.Stat(p); err == nil && fi.Mode().IsRegular() && fi.Mode().Perm()&0o111 != 0 {
			return p
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p
	}
	return ""
}
