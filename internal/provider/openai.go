package provider

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"llm-eval/internal/config"
)

// OpenAI speaks the chat-completions protocol used by llama-server and the
// common self-hosted gateways.
type OpenAI struct {
	baseURL string
	name    string
	apiKey  string
	client  *http.Client
}

// NewOpenAI builds an OpenAI-compatible provider. baseURL is the server root,
// e.g. "http://localhost:8033"; a trailing "/v1" segment is accepted and
// folded away so both forms of the URL work.
func NewOpenAI(baseURL, name, apiKey string, timeoutMS int) *OpenAI {
	if name == "" {
		name = baseURL
	}
	return &OpenAI{
		baseURL: normalizeBaseURL(baseURL),
		name:    name,
		apiKey:  apiKey,
		client:  defaultClient(timeoutMS),
	}
}

func (o *OpenAI) Name() string              { return o.name }
func (o *OpenAI) Protocol() config.Provider { return config.ProviderOpenAI }

func (o *OpenAI) headers() map[string]string {
	h := map[string]string{"Content-Type": "application/json"}
	if o.apiKey != "" {
		h["Authorization"] = "Bearer " + o.apiKey
	}
	return h
}

func (o *OpenAI) ListModels(ctx context.Context) ([]string, error) {
	res, err := getJSON(ctx, o.client, o.baseURL+"/v1/models", o.headers())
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

// samplingPayload folds the neutral sampling fields into the OpenAI wire keys,
// omitting anything unset.
func samplingPayload(s config.SamplingConfig) map[string]any {
	out := map[string]any{}
	if s.Temperature != nil {
		out["temperature"] = *s.Temperature
	}
	if s.TopK != nil {
		out["top_k"] = *s.TopK
	}
	if s.TopP != nil {
		out["top_p"] = *s.TopP
	}
	if s.MinP != nil {
		out["min_p"] = *s.MinP
	}
	if s.ReasoningEffort != nil {
		out["reasoning_effort"] = *s.ReasoningEffort
	}
	if s.MaxTokens != nil && *s.MaxTokens > 0 {
		out["max_tokens"] = *s.MaxTokens
	}
	return out
}

func (o *OpenAI) Complete(ctx context.Context, req ChatRequest) (*Completion, error) {
	payload := map[string]any{
		"model":    req.Model,
		"messages": encodeMessages(req.Messages),
	}
	for k, v := range samplingPayload(req.Sampling) {
		payload[k] = v
	}
	if len(req.Tools) > 0 {
		payload["tools"] = req.Tools
		if req.ToolChoice != "" {
			payload["tool_choice"] = req.ToolChoice
		}
	}

	res, err := postJSON(ctx, o.client, o.baseURL+"/v1/chat/completions", o.headers(), payload)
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
	completion := parseOpenAICompletion(obj)
	if reason := NullReplyReason(completion); reason != "" {
		return nil, &RequestError{Kind: ErrTransient, Body: reason}
	}
	return completion, nil
}

func parseOpenAICompletion(obj map[string]any) *Completion {
	c := &Completion{Raw: obj, FinishReason: "stop"}
	choices := asList(obj["choices"])
	if len(choices) > 0 {
		choice := asMap(choices[0])
		if fr := asString(choice["finish_reason"]); fr != "" {
			c.FinishReason = fr
		}
		msg := asMap(choice["message"])
		c.Content = asString(msg["content"])
		c.Reasoning = asString(msg["reasoning_content"])
		if calls := asList(msg["tool_calls"]); len(calls) > 0 {
			c.ToolCalls = parseToolCallList(calls)
		}
	}
	usage := asMap(obj["usage"])
	c.Usage.PromptTokens = asInt(usage["prompt_tokens"])
	c.Usage.CompletionTokens = asInt(usage["completion_tokens"])
	c.Usage.TotalTokens = asInt(usage["total_tokens"])
	if c.Usage.TotalTokens == 0 {
		c.Usage.TotalTokens = c.Usage.PromptTokens + c.Usage.CompletionTokens
	}
	timings := asMap(obj["timings"])
	if timings != nil {
		c.HasTimings = true
		c.Timings.PredictedMS = asFloat(timings["predicted_ms"])
		c.Timings.PredictedPerSecond = asFloat(timings["predicted_per_second"])
	}
	return c
}

// encodeMessages folds neutral messages into the OpenAI wire shape.
func encodeMessages(in []Message) []map[string]any {
	out := make([]map[string]any, 0, len(in))
	for _, m := range in {
		wire := map[string]any{"role": string(m.Role), "content": m.Content}
		switch {
		case m.Role == RoleTool:
			wire["tool_call_id"] = m.ToolCallID
		case len(m.ToolCalls) > 0:
			calls := make([]map[string]any, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				typ := tc.Type
				if typ == "" {
					typ = "function"
				}
				calls = append(calls, map[string]any{
					"id":   tc.ID,
					"type": typ,
					"function": map[string]any{
						"name":      tc.Function.Name,
						"arguments": argumentsString(tc.Function.Arguments),
					},
				})
			}
			wire["tool_calls"] = calls
		}
		out = append(out, wire)
	}
	return out
}

// normalizeBaseURL reduces a user-supplied endpoint to its scheme+host root.
// Trailing slashes and a trailing "/v1" segment are folded away, since the
// providers re-append their own versioned paths.
func normalizeBaseURL(u string) string {
	u = trimSlash(u)
	if strings.HasSuffix(u, "/v1") {
		u = trimSlash(u[:len(u)-len("/v1")])
	}
	return u
}

func trimSlash(u string) string {
	for len(u) > 0 && u[len(u)-1] == '/' {
		u = u[:len(u)-1]
	}
	return u
}
