package provider

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"llm-eval/internal/config"
)

// defaultMaxTokens bounds a completion when the caller sets no token limit.
// Anthropic's Messages API requires max_tokens, so a limit must always be sent.
const defaultMaxTokens = 8192

// anthropicVersion is the API version header required by the Messages endpoint.
const anthropicVersion = "2023-06-01"

// Anthropic speaks the Messages protocol.
type Anthropic struct {
	baseURL string
	name    string
	apiKey  string
	client  *http.Client
}

// NewAnthropic builds an Anthropic provider. baseURL is the API root, e.g.
// "https://api.anthropic.com".
func NewAnthropic(baseURL, name, apiKey string, timeoutMS int) *Anthropic {
	if name == "" {
		name = baseURL
	}
	return &Anthropic{
		baseURL: normalizeBaseURL(baseURL),
		name:    name,
		apiKey:  apiKey,
		client:  defaultClient(timeoutMS),
	}
}

func (a *Anthropic) Name() string              { return a.name }
func (a *Anthropic) Protocol() config.Provider { return config.ProviderAnthropic }

func (a *Anthropic) headers() map[string]string {
	h := map[string]string{
		"Content-Type":      "application/json",
		"anthropic-version": anthropicVersion,
	}
	if a.apiKey != "" {
		h["x-api-key"] = a.apiKey
	}
	return h
}

func (a *Anthropic) ListModels(ctx context.Context) ([]string, error) {
	res, err := getJSON(ctx, a.client, a.baseURL+"/v1/models", a.headers())
	if err != nil {
		return nil, err
	}
	if res.Status >= 400 {
		return nil, fmt.Errorf("list models: HTTP %d: %s", res.Status, clip(string(res.Body), 300))
	}
	obj, err := decodeBody(res.Body)
	if err != nil {
		return nil, fmt.Errorf("list models: invalid JSON: %s", clip(string(res.Body), 300))
	}
	var ids []string
	for _, m := range asList(field(obj, "data")) {
		if id := asString(asMap(m)["id"]); id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}

// encodeAnthropicMessages folds the neutral messages into Anthropic's shape:
// system turns aggregate into the top-level system field; assistant tool work
// becomes tool_use blocks; and consecutive tool results coalesce into single
// user turns of tool_result blocks, since the Messages API requires strict
// role alternation. Plain turns keep the existing string-content wire form.
func encodeAnthropicMessages(in []Message) (string, []map[string]any) {
	var systemParts []string
	turns := make([]map[string]any, 0, len(in))
	var pending []map[string]any

	flush := func() {
		if len(pending) > 0 {
			turns = append(turns, map[string]any{"role": "user", "content": pending})
			pending = nil
		}
	}
	for _, m := range in {
		switch m.Role {
		case RoleSystem:
			if m.Content != "" {
				systemParts = append(systemParts, m.Content)
			}
		case RoleTool:
			pending = append(pending, map[string]any{
				"type":        "tool_result",
				"tool_use_id": m.ToolCallID,
				"content":     m.Content,
			})
		case RoleAssistant:
			flush()
			if len(m.ToolCalls) > 0 {
				blocks := make([]map[string]any, 0, len(m.ToolCalls)+1)
				if m.Content != "" {
					blocks = append(blocks, map[string]any{"type": "text", "text": m.Content})
				}
				for _, tc := range m.ToolCalls {
					blocks = append(blocks, map[string]any{
						"type":  "tool_use",
						"id":    tc.ID,
						"name":  tc.Function.Name,
						"input": toolInput(tc.Function.Arguments),
					})
				}
				turns = append(turns, map[string]any{"role": "assistant", "content": blocks})
			} else {
				turns = append(turns, map[string]any{"role": "assistant", "content": m.Content})
			}
		default:
			flush()
			turns = append(turns, map[string]any{"role": string(m.Role), "content": m.Content})
		}
	}
	flush()
	return strings.Join(systemParts, "\n\n"), turns
}

// toolInput decodes a normalized-JSON arguments string into the object form
// Anthropic's tool_use blocks require. Malformed or empty arguments decode to
// an empty object.
func toolInput(arguments string) map[string]any {
	in := map[string]any{}
	if arguments != "" {
		_ = json.Unmarshal([]byte(arguments), &in)
	}
	if in == nil {
		in = map[string]any{}
	}
	return in
}

// translateTools folds OpenAI-shape function schemas into Anthropic's
// {name, description, input_schema} form.
func translateTools(in []map[string]any) []map[string]any {
	out := make([]map[string]any, 0, len(in))
	for _, t := range in {
		fn := asMap(t["function"])
		out = append(out, map[string]any{
			"name":         asString(fn["name"]),
			"description":  asString(fn["description"]),
			"input_schema": fn["parameters"],
		})
	}
	return out
}

// translateToolChoice maps the neutral tool-choice vocabulary onto
// Anthropic's object form.
func translateToolChoice(choice string) map[string]any {
	if choice == "required" {
		choice = "any"
	}
	if choice != "auto" && choice != "none" && choice != "any" {
		choice = "auto"
	}
	return map[string]any{"type": choice}
}

func (a *Anthropic) Complete(ctx context.Context, req ChatRequest) (*Completion, error) {
	system, turns := encodeAnthropicMessages(req.Messages)

	maxTokens := defaultMaxTokens
	if req.Sampling.MaxTokens != nil && *req.Sampling.MaxTokens > 0 {
		maxTokens = *req.Sampling.MaxTokens
	}

	payload := map[string]any{
		"model":      req.Model,
		"max_tokens": maxTokens,
		"messages":   turns,
	}
	if system != "" {
		payload["system"] = system
	}
	if len(req.Tools) > 0 {
		payload["tools"] = translateTools(req.Tools)
		if req.ToolChoice != "" {
			payload["tool_choice"] = translateToolChoice(req.ToolChoice)
		}
	}
	if req.Sampling.Temperature != nil {
		payload["temperature"] = *req.Sampling.Temperature
	}
	if req.Sampling.TopP != nil {
		payload["top_p"] = *req.Sampling.TopP
	}
	if req.Sampling.TopK != nil {
		payload["top_k"] = *req.Sampling.TopK
	}

	res, err := postJSON(ctx, a.client, a.baseURL+"/v1/messages", a.headers(), payload)
	if err != nil {
		return nil, &RequestError{Kind: ClassifyTransport(err), Cause: err}
	}
	if res.Status >= 400 {
		return nil, &RequestError{
			Kind:   ClassifyStatus(res.Status),
			Status: res.Status,
			Body:   string(res.Body),
		}
	}
	obj, err := decodeBody(res.Body)
	if err != nil {
		return nil, &RequestError{Kind: ErrTransient, Body: string(res.Body)}
	}
	completion := parseAnthropicCompletion(obj)
	if reason := NullReplyReason(completion); reason != "" {
		return nil, &RequestError{Kind: ErrTransient, Body: reason}
	}
	return completion, nil
}

func parseAnthropicCompletion(obj map[string]any) *Completion {
	c := &Completion{Raw: obj, FinishReason: mapStopReason(asString(obj["stop_reason"]))}

	var texts []string
	var calls []ToolCall
	for _, blk := range asList(obj["content"]) {
		b := asMap(blk)
		switch asString(b["type"]) {
		case "text":
			texts = append(texts, asString(b["text"]))
		case "tool_use":
			calls = append(calls, ToolCall{
				ID:   asString(b["id"]),
				Type: "function",
				Function: ToolFunction{
					Name:      asString(b["name"]),
					Arguments: argumentsString(b["input"]),
				},
			})
		}
	}
	c.Content = strings.Join(texts, "")
	if len(calls) > 0 {
		c.ToolCalls = calls
	}

	usage := asMap(obj["usage"])
	c.Usage.PromptTokens = asInt(usage["input_tokens"])
	c.Usage.CompletionTokens = asInt(usage["output_tokens"])
	c.Usage.TotalTokens = c.Usage.PromptTokens + c.Usage.CompletionTokens

	return c
}

// mapStopReason folds Anthropic stop reasons onto the neutral vocabulary.
func mapStopReason(reason string) string {
	switch reason {
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	case "end_turn", "stop_sequence", "":
		return "stop"
	default:
		return reason
	}
}
