package grader

import (
	"context"
	"fmt"
	"strings"
	"time"

	"llm-eval/internal/config"
	"llm-eval/internal/provider"
)

// LLMGrader delegates answer extraction to a judge model over a chat endpoint.
type LLMGrader struct {
	provider provider.ChatProvider
	model    string
	dataset  string
	retries  int
	delay    time.Duration
}

// NewLLM builds an LLM judge that calls the given endpoint.
func NewLLM(p provider.ChatProvider, model, dataset string, retries int, delay time.Duration) *LLMGrader {
	return &LLMGrader{
		provider: p,
		model:    model,
		dataset:  dataset,
		retries:  retries,
		delay:    delay,
	}
}

func (g *LLMGrader) Type() string { return "llm" }

func (g *LLMGrader) systemPrompt() string {
	var examples []string
	for i, ans := range sampleAnswers[g.dataset] {
		examples = append(examples, fmt.Sprintf("Example %d: %s", i+1, ans))
	}
	return "You are an answer extraction system. Your task is to extract the answer from the model's response.\n\n" +
		"Here are some examples of extracted answers to demonstrate what you are supposed to output:\n\n" +
		strings.Join(examples, "\n") + "\n\n" +
		"When extracting the answer, need provide only the extracted answer itself, nothing else. " +
		"If there is no clear answer that can be extracted from the response, reply with 'no answer'."
}

func (g *LLMGrader) userPrompt(pred string) string {
	return "Extract the answer from the following response:\n\n" +
		`"` + pred + `"` + "\n\n" +
		"Please provide only the extracted answer, nothing else. " +
		"If there is no clear answer that can be extracted from the response, reply with 'no answer'."
}

func (g *LLMGrader) Grade(gold, pred string) Result {
	temp := 0.0
	req := provider.ChatRequest{
		Model: g.model,
		Messages: []provider.Message{
			{Role: provider.RoleSystem, Content: g.systemPrompt()},
			{Role: provider.RoleUser, Content: g.userPrompt(pred)},
		},
		Sampling: config.SamplingConfig{Temperature: &temp},
	}
	ctx, cancel := context.WithTimeout(context.Background(), judgeTimeout)
	defer cancel()
	completion, err := provider.CompleteWithRetry(ctx, g.provider, req, g.retries, g.delay)
	if err != nil {
		return Result{Correct: false}
	}
	answer := strings.TrimSpace(completion.Content)
	return Result{
		Correct: strings.EqualFold(answer, strings.TrimSpace(gold)),
		Answer:  answer,
	}
}

var judgeTimeout = 120 * time.Second
