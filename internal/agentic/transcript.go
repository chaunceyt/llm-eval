package agentic

import (
	"encoding/json"
	"html"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"llm-eval/internal/provider"
)

// WriteTranscript records one episode: the raw message history as JSON and an
// HTML view showing every reasoning block, reply, tool call and tool result.
// It returns the written paths. taskID keys both files.
func WriteTranscript(messages []provider.Message, destDir, taskID, meta string) (string, string, error) {
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return "", "", err
	}
	jsonPath := filepath.Join(destDir, taskID+".json")
	raw, err := json.MarshalIndent(messages, "", "  ")
	if err != nil {
		return "", "", err
	}
	if err := os.WriteFile(jsonPath, append(raw, '\n'), 0o644); err != nil {
		return "", "", err
	}
	htmlPath := filepath.Join(destDir, taskID+".html")
	if err := os.WriteFile(htmlPath, []byte(renderTranscriptHTML(messages, taskID, meta)), 0o644); err != nil {
		return "", "", err
	}
	return jsonPath, htmlPath, nil
}

const transcriptCSS = `
body { font-family: system-ui, sans-serif; margin: 0; padding: 16px; background: #fff; color: #222; max-width: 1100px; }
h1 { font-size: 16px; margin: 0 0 4px; }
.meta { font-size: 13px; color: #555; font-family: ui-monospace, Menlo, Consolas, monospace; margin-bottom: 12px; white-space: pre-wrap; }
.msg { border: 1px solid #e1e4e8; border-left-width: 4px; margin: 8px 0; padding: 6px 10px; background: #fafbfc; }
.msg .role { font-size: 12px; font-weight: 600; color: #555; margin-bottom: 4px; }
.system { border-left-color: #888; }
.user { border-left-color: #0969da; }
.nudge { border-left-color: #9a6700; }
.assistant { border-left-color: #1a7f37; background: #fff; }
.tool { border-left-color: #8250df; }
.tool.err { border-left-color: #cf222e; }
pre { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; background: #fff; border: 1px solid #e1e4e8; padding: 6px 8px; margin: 4px 0; white-space: pre-wrap; word-wrap: break-word; }
.reasoning pre { color: #57606a; background: #f6f8fa; }
.call { font-size: 12px; font-weight: 600; color: #8250df; margin-top: 6px; }
details > summary { cursor: pointer; font-size: 12px; color: #555; }
.empty { font-size: 12px; color: #888; font-style: italic; }
`

func renderTranscriptHTML(messages []provider.Message, title, meta string) string {
	names := map[string]string{}
	for _, m := range messages {
		for _, c := range m.ToolCalls {
			names[c.ID] = c.Function.Name
		}
	}

	var b strings.Builder
	b.WriteString("<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"UTF-8\">\n")
	b.WriteString(htmlEscapeTitle(title))
	b.WriteString("\n<style>" + transcriptCSS + "</style>\n</head>\n<body>\n")
	b.WriteString("<h1>" + html.EscapeString(title) + "</h1>\n")
	b.WriteString("<div class=\"meta\">" + html.EscapeString(meta) + "</div>\n")

	turn := 0
	for _, m := range messages {
		switch m.Role {
		case provider.RoleAssistant:
			turn++
			var body strings.Builder
			if m.Reasoning != "" {
				body.WriteString("<details class=\"reasoning\" open><summary>reasoning (" +
					itoa(len(m.Reasoning)) + " chars)</summary>" +
					pre(m.Reasoning) + "</details>")
			}
			if strings.TrimSpace(m.Content) != "" {
				body.WriteString(pre(m.Content))
			}
			for _, c := range m.ToolCalls {
				body.WriteString(renderCall(c))
			}
			if body.Len() == 0 {
				body.WriteString("<div class=\"empty\">(empty reply)</div>")
			}
			b.WriteString("<div class=\"msg assistant\"><div class=\"role\">assistant &middot; turn " +
				itoa(turn) + "</div>" + body.String() + "</div>")
		case provider.RoleTool:
			name := names[m.ToolCallID]
			if name == "" {
				name = "?"
			}
			cls := "tool"
			if strings.HasPrefix(m.Content, "Error") {
				cls = "tool err"
			}
			b.WriteString("<div class=\"msg " + cls + "\"><div class=\"role\">tool result &middot; " +
				html.EscapeString(name) + "</div>" + pre(m.Content) + "</div>")
		case provider.RoleSystem:
			b.WriteString("<div class=\"msg system\"><details><summary>system prompt</summary>" +
				pre(m.Content) + "</details></div>")
		default:
			role := string(m.Role)
			cls, label := role, role
			if m.Content == nudge {
				cls, label = "nudge", "user (nudge)"
			}
			b.WriteString("<div class=\"msg " + html.EscapeString(cls) + "\"><div class=\"role\">" +
				html.EscapeString(label) + "</div>" + pre(m.Content) + "</div>")
		}
	}
	b.WriteString("\n</body>\n</html>\n")
	return b.String()
}

func renderCall(c provider.ToolCall) string {
	shown, err := json.MarshalIndent(c.Function.Arguments, "", "  ")
	if err != nil {
		shown = []byte("(invalid JSON)\n" + c.Function.Arguments)
	}
	return "<div class=\"call\">&rarr; " + html.EscapeString(c.Function.Name) +
		" <span style=\"font-weight:400;color:#888\">" + html.EscapeString(c.ID) + "</span></div>" +
		pre(string(shown))
}

func pre(s string) string { return "<pre>" + html.EscapeString(s) + "</pre>" }

func htmlEscapeTitle(s string) string {
	return "<title>" + html.EscapeString(s) + "</title>"
}

func itoa(n int) string {
	return strconv.Itoa(n)
}
