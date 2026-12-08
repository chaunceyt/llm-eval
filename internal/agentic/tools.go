package agentic

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	maxReadLines  = 400
	maxToolChars  = 12000
	maxSearchHits = 60
)

// ToolSchemas returns the OpenAI-shape function schemas for the whole tool
// set. Other protocols translate them into their own wire form.
func ToolSchemas() []map[string]any {
	strProp := func(desc string) map[string]any {
		return map[string]any{"type": "string", "description": desc}
	}
	intProp := func(desc string) map[string]any {
		return map[string]any{"type": "integer", "description": desc}
	}
	boolProp := func(desc string) map[string]any {
		return map[string]any{"type": "boolean", "description": desc}
	}
	fn := func(name, desc string, props map[string]any, required ...string) map[string]any {
		return map[string]any{"type": "function", "function": map[string]any{
			"name":         name,
			"description":  desc,
			"parameters": map[string]any{
				"type":       "object",
				"properties": props,
				"required":   required,
			},
		}}
	}
	filePath := func() map[string]any {
		return strProp("File path relative to the repository root.")
	}
	return []map[string]any{
		fn("list_files", "List files in the repository.",
			map[string]any{"path": strProp("Directory relative to the repository root. Omit for the whole tree.")}),
		fn("read_file",
			"Read a file. Output is prefixed with 1-based line numbers. Give "+
				"start_line/end_line to read only part of a large file.",
			map[string]any{
				"path":       filePath(),
				"start_line": intProp("First line to read, 1-based, inclusive."),
				"end_line":   intProp("Last line to read, 1-based, inclusive."),
			}, "path"),
		fn("search",
			"Search the repository with a regular expression (Go/RE2 syntax). "+
				"Returns matching lines with their file and line number.",
			map[string]any{
				"pattern": strProp("Go (RE2) regular expression."),
				"path":    strProp("Limit the search to this subdirectory."),
				"glob":    strProp("Limit to files matching this glob, e.g. '*.py'."),
			}, "pattern"),
		fn("edit_lines",
			"Replace an inclusive 1-based line range with new text. Line numbers "+
				"refer to the file as it is now, so re-read it after any edit that "+
				"changed the number of lines.",
			map[string]any{
				"path":       filePath(),
				"start_line": intProp("First line to replace, 1-based, inclusive."),
				"end_line":   intProp("Last line to replace, 1-based, inclusive."),
				"new_text":   strProp("Replacement text. Use an empty string to delete the range."),
			}, "path", "start_line", "end_line", "new_text"),
		fn("edit_replace",
			"Replace an exact snippet of text. The snippet must occur exactly "+
				"once in the file unless replace_all is set.",
			map[string]any{
				"path":         filePath(),
				"old_text":     strProp("Exact text to find, including indentation."),
				"new_text":     strProp("Replacement text."),
				"replace_all":  boolProp("Replace every occurrence instead of requiring exactly one."),
			}, "path", "old_text", "new_text"),
		fn("write_file",
			"Write a whole file, creating or overwriting it. Prefer the edit "+
				"tools for changes to existing files.",
			map[string]any{
				"path":    filePath(),
				"content": strProp("Full new file contents."),
			}, "path", "content"),
		fn("lint",
			"Run the language's linter and type checker over the repository and "+
				"return the diagnostics. This is the only feedback available; the "+
				"test suite cannot be run.",
			map[string]any{"path": strProp("Limit to this file or directory.")}),
		fn("finish",
			"Declare the task complete and end the session. This is the only "+
				"way to end it; call this once the change is made.",
			map[string]any{"summary": strProp("Brief description of the change made.")}),
	}
}

// ToolBox executes tool calls against one workspace and returns plain text
// results. Failures are reported as ordinary text rather than raised, because
// how a model recovers from a rejected edit is part of what is being measured.
type ToolBox struct {
	ws            *Workspace
	linter        func(ctx context.Context, target string) string
	ctx           context.Context
	calls         int
	errors        int
	edits         int
	finished      bool
	finishSummary string
	perTool       map[string]int
}

// NewToolBox binds a toolbox to a workspace. linter performs the language's
// lint and type check; nil disables lint with an explicit error.
func NewToolBox(ws *Workspace, linter func(ctx context.Context, target string) string) *ToolBox {
	return &ToolBox{
		ws: ws, linter: linter,
		ctx:     context.Background(),
		perTool: map[string]int{},
	}
}

// Dispatch runs one tool call. arguments is the normalized-JSON argument
// document; decode failures and Error-prefixed results are both counted.
func (tb *ToolBox) Dispatch(name string, arguments string) string {
	tb.calls++
	tb.perTool[name]++
	var args map[string]any
	if arguments == "" {
		arguments = "{}"
	}
	if err := json.Unmarshal([]byte(arguments), &args); err != nil {
		tb.errors++
		return fmt.Sprintf("Error: arguments for %q were not valid JSON.", name)
	}
	var result string
	switch name {
	case "list_files":
		result = tb.listFiles(args)
	case "read_file":
		result = tb.readFile(args)
	case "search":
		result = tb.search(args)
	case "edit_lines":
		result = tb.editLines(args)
	case "edit_replace":
		result = tb.editReplace(args)
	case "write_file":
		result = tb.writeFile(args)
	case "lint":
		result = tb.lint(args)
	case "finish":
		result = tb.finish(args)
	default:
		result = fmt.Sprintf("Error: unknown tool %q.", name)
	}
	if strings.HasPrefix(result, "Error:") {
		tb.errors++
	}
	return clipText(result)
}

// Finished reports whether the agent declared the task complete.
func (tb *ToolBox) Finished() bool { return tb.finished }

// FinishSummary is the agent's declared description of the change.
func (tb *ToolBox) FinishSummary() string { return tb.finishSummary }

func (tb *ToolBox) escapeAttempts() int { return tb.ws.escapeAttempts }

func (tb *ToolBox) listFiles(a map[string]any) string {
	base, err := tb.ws.resolveArg(a, "path", ".")
	if err != nil {
		return errText(err)
	}
	if fi, err := os.Stat(base); err != nil || !fi.IsDir() {
		return fmt.Sprintf("Error: %v does not exist.", asTextArg(a["path"], "."))
	}
	var lines []string
	for _, p := range tb.ws.Files() {
		if p == base || hasParent(p, base) {
			fi, _ := os.Stat(p)
			var size int64
			if fi != nil {
				size = fi.Size()
			}
			lines = append(lines, fmt.Sprintf("%s\t%d bytes", tb.ws.Rel(p), size))
		}
	}
	if len(lines) == 0 {
		return "(no files)"
	}
	return strings.Join(lines, "\n")
}

func (tb *ToolBox) readFile(a map[string]any) string {
	path, err := tb.ws.resolveArg(a, "path", "")
	if err != nil {
		return errText(err)
	}
	if !isFile(path) {
		return fmt.Sprintf("Error: %s is not a file.", asTextArg(a["path"], ""))
	}
	text, err := os.ReadFile(path)
	if err != nil {
		return errText(err)
	}
	lines := splitLines(string(text))
	start := intArg(a["start_line"], 1)
	if start < 1 {
		start = 1
	}
	end := intArg(a["end_line"], len(lines))
	if end > len(lines) {
		end = len(lines)
	}
	if end < start {
		end = start - 1
	}
	if start > len(lines) {
		return fmt.Sprintf("Error: %s has only %d lines.", asTextArg(a["path"], ""), len(lines))
	}
	window := lines[start-1 : end]
	note := ""
	if len(window) > maxReadLines {
		window = window[:maxReadLines]
		note = fmt.Sprintf("\n... [showing %d of %d requested lines; re-read with start_line/end_line for the rest]",
			maxReadLines, end-start+1)
	}
	header := fmt.Sprintf("%s (%d lines total)\n", asTextArg(a["path"], ""), len(lines))
	return header + numbered(window, start) + note
}

func (tb *ToolBox) search(a map[string]any) string {
	pattern, _ := a["pattern"].(string)
	rx, err := regexp.Compile(pattern)
	if err != nil {
		return fmt.Sprintf("Error: bad regular expression: %v", err)
	}
	base, err := tb.ws.resolveArg(a, "path", ".")
	if err != nil {
		return errText(err)
	}
	glob, _ := a["glob"].(string)
	var hits []string
	scanned := 0
	for _, p := range tb.ws.Files() {
		if p != base && !hasParent(p, base) {
			continue
		}
		if glob != "" && !globMatch(glob, p) {
			continue
		}
		text, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		scanned++
		for i, line := range splitLines(string(text)) {
			if rx.MatchString(line) {
				hits = append(hits, fmt.Sprintf("%s:%d:%s", tb.ws.Rel(p), i+1, clipLine(line, 200)))
				if len(hits) >= maxSearchHits {
					return strings.Join(hits, "\n") +
						fmt.Sprintf("\n... [stopped at %d matches; narrow the pattern]", maxSearchHits)
				}
			}
		}
	}
	if len(hits) == 0 {
		return fmt.Sprintf("No matches for %q in %d file(s).", pattern, scanned)
	}
	return strings.Join(hits, "\n")
}

func (tb *ToolBox) editLines(a map[string]any) string {
	path, err := tb.ws.resolveArg(a, "path", "")
	if err != nil {
		return errText(err)
	}
	if !isFile(path) {
		return fmt.Sprintf("Error: %s is not a file.", asTextArg(a["path"], ""))
	}
	text, err := os.ReadFile(path)
	if err != nil {
		return errText(err)
	}
	lines := splitLines(string(text))
	start, end := intArg(a["start_line"], 0), intArg(a["end_line"], 0)
	if start < 1 || start > len(lines) {
		return fmt.Sprintf("Error: start_line %d out of range; %s has %d lines.",
			start, asTextArg(a["path"], ""), len(lines))
	}
	if end < start || end > len(lines) {
		return fmt.Sprintf("Error: end_line %d out of range; must be between %d and %d.",
			end, start, len(lines))
	}
	newLines := splitLines(textArg(a["new_text"]))
	// Rebuild into a fresh slice: appending onto lines[:start-1] would grow
	// within the shared backing array and clobber the elements lines[end:]
	// aliases.
	head := make([]string, 0, len(lines)+len(newLines))
	head = append(head, lines[:start-1]...)
	head = append(head, newLines...)
	head = append(head, lines[end:]...)
	var replaced string
	if len(head) > 0 {
		replaced = strings.Join(head, "\n") + "\n"
	}
	if err := os.WriteFile(path, []byte(replaced), 0o644); err != nil {
		return errText(err)
	}
	tb.edits++
	delta := len(newLines) - (end - start + 1)
	if delta != 0 {
		return fmt.Sprintf("Replaced lines %d-%d of %s (%d -> %d lines, %+.d). Later line numbers have shifted.",
			start, end, asTextArg(a["path"], ""), end-start+1, len(newLines), delta)
	}
	return fmt.Sprintf("Replaced lines %d-%d of %s.", start, end, asTextArg(a["path"], ""))
}

func (tb *ToolBox) editReplace(a map[string]any) string {
	path, err := tb.ws.resolveArg(a, "path", "")
	if err != nil {
		return errText(err)
	}
	if !isFile(path) {
		return fmt.Sprintf("Error: %s is not a file.", asTextArg(a["path"], ""))
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return errText(err)
	}
	text := string(b)
	oldText, newText := textArg(a["old_text"]), textArg(a["new_text"])
	if oldText == "" {
		return "Error: old_text must not be empty."
	}
	n := strings.Count(text, oldText)
	if n == 0 {
		return fmt.Sprintf("Error: old_text not found in %s. It must match exactly, including indentation.",
			asTextArg(a["path"], ""))
	}
	if n > 1 && !asBool(a["replace_all"]) {
		return fmt.Sprintf("Error: old_text occurs %d times in %s. Include more surrounding context to make it unique, or set replace_all.",
			n, asTextArg(a["path"], ""))
	}
	if err := os.WriteFile(path, []byte(strings.ReplaceAll(text, oldText, newText)), 0o644); err != nil {
		return errText(err)
	}
	tb.edits++
	return fmt.Sprintf("Replaced %d occurrence(s) in %s.", n, asTextArg(a["path"], ""))
}

func (tb *ToolBox) writeFile(a map[string]any) string {
	path, err := tb.ws.resolveArg(a, "path", "")
	if err != nil {
		return errText(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return errText(err)
	}
	existed := isFile(path)
	if err := os.WriteFile(path, []byte(textArg(a["content"])), 0o644); err != nil {
		return errText(err)
	}
	tb.edits++
	verb := "Created"
	if existed {
		verb = "Overwrote"
	}
	return fmt.Sprintf("%s %s.", verb, asTextArg(a["path"], ""))
}

func (tb *ToolBox) lint(a map[string]any) string {
	if tb.linter == nil {
		return "Error: no linter is configured for this task."
	}
	target, _ := a["path"].(string)
	if target != "" {
		if _, err := tb.ws.Resolve(target); err != nil {
			return errText(err)
		}
	}
	return tb.linter(tb.ctx, target)
}

func (tb *ToolBox) finish(a map[string]any) string {
	tb.finished = true
	tb.finishSummary = textArg(a["summary"])
	return "Task marked complete."
}

// resolveArg pulls a required string argument, defaulting when absent, and
// resolves file/directory paths through the workspace.
func (w *Workspace) resolveArg(a map[string]any, key, def string) (string, error) {
	v, _ := a[key].(string)
	if v == "" {
		v = def
	}
	if v == "" {
		return "", fmt.Errorf("no path given")
	}
	return w.Resolve(v)
}

func clipText(s string) string {
	if len(s) <= maxToolChars {
		return s
	}
	return s[:maxToolChars] + fmt.Sprintf("\n... [truncated, %d more characters]", len(s)-maxToolChars)
}

// numbered renders lines with right-justified 1-based line numbers.
func numbered(lines []string, start int) string {
	width := len(fmt.Sprintf("%d", start+len(lines)-1))
	out := make([]string, len(lines))
	for i, ln := range lines {
		out[i] = fmt.Sprintf("%*d\t%s", width, start+i, ln)
	}
	return strings.Join(out, "\n")
}

func clipLine(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) <= n {
		return s
	}
	return s[:n]
}

// splitLines mirrors Python's str.splitlines for our purposes: split on
// newlines, dropping one single trailing newline.
func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	lines := strings.Split(s, "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func isFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular()
}

func globMatch(glob, path string) bool {
	if ok, _ := filepath.Match(glob, filepath.Base(path)); ok {
		return true
	}
	if ok, _ := filepath.Match(glob, filepath.ToSlash(path)); ok {
		return true
	}
	return false
}

func errText(err error) string { return fmt.Sprintf("Error: %v", err) }

func textArg(v any) string {
	s, _ := v.(string)
	return s
}

func asTextArg(v any, def string) string {
	if s, ok := v.(string); ok {
		return s
	}
	return def
}

func intArg(v any, def int) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	}
	return def
}

func asBool(v any) bool {
	b, _ := v.(bool)
	return b
}
