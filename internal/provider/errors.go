package provider

import (
	"context"
	"errors"
	"fmt"
)

// ErrorKind classifies a failed completion so retry policy can be shared.
type ErrorKind int

const (
	// ErrTransient marks failures worth resending: non-timeout transport
	// errors, retryable HTTP statuses, malformed bodies, and empty replies.
	ErrTransient ErrorKind = iota
	// ErrFatal marks failures that will not change on resend: client
	// timeouts, context cancellations, and non-retryable HTTP statuses.
	ErrFatal
)

// RequestError is a failed completion attempt with enough detail to decide
// whether a resend is worthwhile and to report the final failure.
type RequestError struct {
	Kind   ErrorKind
	Status int    // HTTP status, or 0 for a transport-level failure
	Body   string // truncated response body, when one was received
	Cause  error
}

func (e *RequestError) Error() string {
	where := "request"
	if e.Status != 0 {
		where = fmt.Sprintf("HTTP %d", e.Status)
	}
	if e.Cause != nil {
		return fmt.Sprintf("%s: %v", where, e.Cause)
	}
	if e.Body != "" {
		return fmt.Sprintf("%s: %s", where, clip(e.Body, 300))
	}
	return where
}

func (e *RequestError) Unwrap() error { return e.Cause }

// ServerError is raised when every retry has been spent.
type ServerError struct {
	Reason   string
	Attempts int
}

func (e *ServerError) Error() string {
	plural := ""
	if e.Attempts != 1 {
		plural = "s"
	}
	return fmt.Sprintf("%s (after %d attempt%s)", e.Reason, e.Attempts, plural)
}

// retryableHTTP are client statuses that may clear on a resend.
var retryableHTTP = map[int]bool{408: true, 409: true, 425: true, 429: true}

// ClassifyStatus maps an HTTP status to a retry class.
func ClassifyStatus(status int) ErrorKind {
	if status >= 500 || retryableHTTP[status] {
		return ErrTransient
	}
	if status >= 400 {
		return ErrFatal
	}
	return ErrTransient
}

// ClassifyTransport maps a transport-level failure to a retry class. Client
// timeouts and context cancellations are fatal: they indicate compute already
// spent, or an operator stop, and resending only wastes more.
func ClassifyTransport(err error) ErrorKind {
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return ErrFatal
	}
	return ErrTransient
}

// clip truncates a body for reporting.
func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}
