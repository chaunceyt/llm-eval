package agentic

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Workspace is a private, writable copy of one task's repository. Every tool
// path resolves through here, and confinement is checked on the fully
// resolved path, so a symlink planted inside the tree cannot be used to read
// or write outside it.
type Workspace struct {
	root           string
	escapeAttempts int
}

// NewWorkspace confines a workspace to a resolved repository root.
func NewWorkspace(root string) (*Workspace, error) {
	res, err := resolvePath(root)
	if err != nil {
		return nil, err
	}
	fi, err := os.Stat(res)
	if err != nil || !fi.IsDir() {
		return nil, fmt.Errorf("workspace root %s is not a directory", root)
	}
	return &Workspace{root: res}, nil
}

// Root exposes the resolved root.
func (w *Workspace) Root() string { return w.root }

// Resolve maps a relative (or absolute) path onto the workspace and checks
// confinement on the resolved result. Escape attempts are counted, because
// how a model probes the boundary is part of what is being measured.
func (w *Workspace) Resolve(rel string) (string, error) {
	if strings.TrimSpace(rel) == "" {
		w.escapeAttempts++
		return "", fmt.Errorf("no path given")
	}
	var candidate string
	if filepath.IsAbs(rel) {
		candidate = rel
	} else {
		candidate = filepath.Join(w.root, rel)
	}
	res, err := resolvePath(candidate)
	if err != nil {
		return "", err
	}
	if res == "" {
		return "", fmt.Errorf("cannot resolve %q", rel)
	}
	if res != w.root && !hasParent(res, w.root) {
		w.escapeAttempts++
		return "", fmt.Errorf("path %q is outside the repository", rel)
	}
	return res, nil
}

// Rel renders a workspace path relative to the root.
func (w *Workspace) Rel(p string) string {
	rel, err := filepath.Rel(w.root, p)
	if err != nil {
		return p
	}
	return filepath.ToSlash(rel)
}

// Files lists regular files in the tree, skipping bytecode caches.
func (w *Workspace) Files() []string {
	var out []string
	_ = filepath.Walk(w.root, func(p string, fi os.FileInfo, err error) error {
		if err != nil || !fi.Mode().IsRegular() {
			return nil
		}
		for _, part := range strings.Split(w.Rel(p), "/") {
			if part == "__pycache__" {
				return nil
			}
		}
		out = append(out, p)
		return nil
	})
	sort.Strings(out)
	return out
}

// Snapshot maps every readable file to its contents, keyed by relative path.
func (w *Workspace) Snapshot() map[string]string {
	out := map[string]string{}
	for _, p := range w.Files() {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		out[w.Rel(p)] = string(b)
	}
	return out
}

// Materialise writes a path-to-content map out as a real directory tree.
func Materialise(files map[string]string, dest string) error { return materialise(files, dest) }

// resolvePath normalizes p, resolving symlinks along the longest existing
// prefix. A nonexistent final element (a write target) does not defeat
// resolution; its existing ancestors still pin down where it lands.
func resolvePath(p string) (string, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	res, err := filepath.EvalSymlinks(abs)
	if err == nil {
		return filepath.Clean(res), nil
	}
	var oserr *os.PathError
	if !errors.As(err, &oserr) {
		return "", err
	}
	for dir := filepath.Dir(abs); ; dir = filepath.Dir(dir) {
		if r, err := filepath.EvalSymlinks(dir); err == nil {
			rest, err := filepath.Rel(dir, abs)
			if err != nil {
				return "", err
			}
			return filepath.Clean(filepath.Join(r, rest)), nil
		}
		if dir == filepath.Dir(dir) {
			return "", fmt.Errorf("cannot resolve %s: %w", p, oserr)
		}
	}
}

// hasParent reports whether p is strictly inside parent. Both arguments are
// absolute and cleaned, so a prefix check with a path-boundary test is exact
// and loop-free (a Dir-walk spins once it reaches the filesystem root).
func hasParent(p, parent string) bool {
	if p == "" || parent == "" || p == parent {
		return false
	}
	if !strings.HasPrefix(p, parent) {
		return false
	}
	return p[len(parent)] == '/'
}
