// Package provider normalizes inference endpoints behind one interface.
//
// Two wire protocols are supported: the OpenAI-compatible chat-completions API
// (llama-server and common self-hosted gateways) and Anthropic's Messages API.
// Each implementation translates a neutral ChatRequest into its protocol and
// folds the response back into a neutral Completion so that retry policy,
// null-reply detection, and downstream grading are written once.
package provider

import "llm-eval/internal/config"

// Role tags a chat message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ToolFunction names a tool and carries its arguments as a JSON document.
// Arguments is normalized to its JSON string form on parse-back; encoders
// accept the string and re-decode where the protocol requires an object.
// The JSON tags render the transcript's wire form.
type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCall is one tool invocation emitted by the model.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// Message is one turn of a conversation.
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content"`
	// Reasoning carries an assistant turn's reasoning content when the server
	// reports it; echoed back on subsequent requests.
	Reasoning string `json:"reasoning,omitempty"`

	// ToolCalls carries an assistant turn's tool invocations; ToolCallID
	// identifies the invocation a role-Tool message answers.
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// Usage reports token accounting for a completion.
type Usage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
}

// Timings carries generation-speed figures when the server reports them.
type Timings struct {
	PredictedMS        float64
	PredictedPerSecond float64
}

// Completion is the protocol-neutral result of one chat request.
type Completion struct {
	Content      string
	Reasoning    string
	FinishReason string
	ToolCalls    []ToolCall
	Usage        Usage
	Timings      Timings
	HasTimings   bool
	Raw          map[string]any
}

// ChatRequest is the protocol-neutral input to a completion.
type ChatRequest struct {
	Model    string
	Messages []Message
	Sampling config.SamplingConfig

	// Tools carries OpenAI-shape function schemas ({type:"function",
	// function:{name,description,parameters}}); each protocol translates them
	// into its own wire form. ToolChoice steers selection when Tools is set
	// ("auto", "none", "required"); empty leaves the server's default.
	Tools      []map[string]any
	ToolChoice string
}

// NullReplyReason reports why a completion carries no usable reply, or "" when
// it does. A reply is usable when it carries content, reasoning, or tool work.
func NullReplyReason(c *Completion) string {
	if c == nil {
		return "completion is nil"
	}
	if c.Content != "" || c.Reasoning != "" || len(c.ToolCalls) > 0 {
		return ""
	}
	return "reply is empty"
}
