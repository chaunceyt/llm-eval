// Package config holds the pure-data configuration shared across the harness.
package config

import (
	"fmt"
	"net/url"
	"strings"
)

// Provider names the wire protocol of an inference endpoint.
type Provider string

const (
	ProviderOpenAI    Provider = "openai"
	ProviderAnthropic Provider = "anthropic"
	// ProviderAuto defers protocol selection to URL inspection.
	ProviderAuto Provider = "auto"
)

// Parse resolves a provider flag value, accepting case-insensitive input.
func ParseProvider(s string) (Provider, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", string(ProviderAuto):
		return ProviderAuto, nil
	case string(ProviderOpenAI):
		return ProviderOpenAI, nil
	case string(ProviderAnthropic):
		return ProviderAnthropic, nil
	default:
		return "", fmt.Errorf("unknown provider %q (want openai, anthropic, or auto)", s)
	}
}

// Detect infers the protocol from an endpoint URL. Anthropic's Messages API
// lives on anthropic.com hosts; anything else is treated as OpenAI-compatible,
// which covers llama-server and the common self-hosted gateways.
func Detect(u string) Provider {
	parsed, err := url.Parse(u)
	if err != nil {
		return ProviderOpenAI
	}
	host := strings.ToLower(parsed.Hostname())
	if host == "" {
		return ProviderOpenAI
	}
	if host == "anthropic.com" || strings.HasSuffix(host, ".anthropic.com") {
		return ProviderAnthropic
	}
	return ProviderOpenAI
}

// Resolve folds an explicit selection over URL detection. An explicit choice
// always wins; auto or empty falls through to detection.
func Resolve(selected Provider, endpointURL string) (Provider, error) {
	if selected != "" && selected != ProviderAuto {
		return selected, nil
	}
	return Detect(endpointURL), nil
}

// ServerConfig describes one inference endpoint to evaluate against.
type ServerConfig struct {
	URL       string
	Name      string
	Provider  Provider
	APIKey    string
	TimeoutMS int // per-request wall clock; 0 selects a default
}

// EffectiveProvider returns the protocol this server actually speaks.
func (s ServerConfig) EffectiveProvider() (Provider, error) {
	return Resolve(s.Provider, s.URL)
}

// SamplingConfig carries the decoding parameters forwarded to each request.
// Nil-valued fields are omitted from the wire payload.
type SamplingConfig struct {
	Temperature     *float64
	TopK            *int
	TopP            *float64
	MinP            *float64
	ReasoningEffort *string
	MaxTokens       *int
}

// Float/IntPtr helpers for optional fields.
func FloatPtr(v float64) *float64 { return &v }
func IntPtr(v int) *int           { return &v }
func StrPtr(v string) *string     { return &v }
