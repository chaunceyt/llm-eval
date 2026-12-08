package provider

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// httpResult carries a received response regardless of its status.
type httpResult struct {
	Status int
	Body   []byte
}

// postJSON sends a JSON payload and returns the response. A transport-level
// failure (no response at all) is returned as an error; HTTP statuses are
// returned as httpResult for the caller to classify.
func postJSON(
	ctx context.Context,
	client *http.Client,
	url string,
	headers map[string]string,
	payload any,
) (httpResult, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return httpResult{}, fmt.Errorf("encode request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return httpResult{}, fmt.Errorf("build request: %w", err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return httpResult{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return httpResult{}, fmt.Errorf("read response: %w", err)
	}
	return httpResult{Status: resp.StatusCode, Body: raw}, nil
}

// getJSON performs a GET and returns the response.
func getJSON(
	ctx context.Context,
	client *http.Client,
	url string,
	headers map[string]string,
) (httpResult, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return httpResult{}, fmt.Errorf("build request: %w", err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return httpResult{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return httpResult{}, fmt.Errorf("read response: %w", err)
	}
	return httpResult{Status: resp.StatusCode, Body: raw}, nil
}

// defaultClient builds an HTTP client with a per-request timeout. The default
// is generous because it bounds queue time plus full generation time on slow
// serial local inference; a hung server is still detected, eventually.
func defaultClient(timeoutMS int) *http.Client {
	timeout := time.Duration(timeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = 30 * time.Minute
	}
	return &http.Client{Timeout: timeout}
}
