package provider

import (
	"llm-eval/internal/config"
)

// Build instantiates the provider a server config selects, folding an explicit
// choice over URL detection.
func Build(cfg config.ServerConfig) (ChatProvider, error) {
	proto, err := cfg.EffectiveProvider()
	if err != nil {
		return nil, err
	}
	switch proto {
	case config.ProviderAnthropic:
		return NewAnthropic(cfg.URL, cfg.Name, cfg.APIKey, cfg.TimeoutMS), nil
	default:
		return NewOpenAI(cfg.URL, cfg.Name, cfg.APIKey, cfg.TimeoutMS), nil
	}
}
