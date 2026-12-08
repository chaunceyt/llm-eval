package provider

import (
	"context"

	"llm-eval/internal/config"
)

// ChatProvider speaks one inference protocol. Implementations translate the
// neutral request/response types to their wire format.
type ChatProvider interface {
	// Complete performs one chat completion. Failures are returned as
	// *RequestError carrying a retry Kind.
	Complete(ctx context.Context, req ChatRequest) (*Completion, error)

	// ListModels returns the model ids the endpoint advertises.
	ListModels(ctx context.Context) ([]string, error)

	// Name is a human label for logging.
	Name() string

	// Protocol reports which wire protocol this provider speaks.
	Protocol() config.Provider
}
