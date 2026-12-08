# LLM Evaluation (llm-eval)

Simple Large Language Model (LLM) evaluation tool ported from [llama-eval](https://github.com/ggml-org/llama.cpp/tree/master/examples/llama-eval) (python) to Go using [Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF](https://huggingface.co/Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF) `Q8_0`.


## Download Datasets

* [agentic](https://huggingface.co/datasets/ilintar/SACB)
* [aime2025](https://huggingface.co/datasets/opencompass/AIME2025)
* [aime2026](https://huggingface.co/datasets/MathArena/aime_2026)
* [classeval](https://huggingface.co/datasets/FudanSELab/ClassEval)
* [humaneval](https://huggingface.co/datasets/openai/openai_humaneval)
* [gpqa](https://huggingface.co/datasets/ankner/gpqa)
* [gsm8k](https://huggingface.co/datasets/openai/gsm8k)

```bash
mkdir -p testdata/fix

curl -L -o ./testdata/fix/extended-sacb-agentic.parquet https://huggingface.co/datasets/ilintar/SACB/resolve/main/data/extended-00000-of-00001.parquet
curl -L -o ./testdata/fix/test-sacb-agentic.parquet https://huggingface.co/datasets/ilintar/SACB/resolve/main/data/test-00000-of-00001.parquet
curl -L -o ./testdata/fix/aime2025-I.jsonl https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-I.jsonl
curl -L -o ./testdata/fix/aime2025-II.jsonl https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-II.jsonl
curl -L -o ./testdata/fix/aime2026.parquet https://huggingface.co/datasets/MathArena/aime_2026/resolve/main/data/train-00000-of-00001.parquet
curl -L -o ./testdata/fix/classeval.parquet https://huggingface.co/datasets/FudanSELab/ClassEval/resolve/main/data/test-00000-of-00001-5c45fa6e45572491.parquet
curl -L -o ./testdata/fix/humaneval.parquet https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet
curl -L -o ./testdata/fix/gpqa.parquet https://huggingface.co/datasets/ankner/gpqa/resolve/main/data/train-00000-of-00001.parquet
curl -L -o ./testdata/fix/gsm8k.parquet https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet 

```
# Example usage

## Agentic

Runs SACB (Simple Agent Coding Benchmark)

> A multi-turn agentic coding benchmark that needs no Docker. The model is given a small but real repository, a deliberately narrow tool set, and a bug report. It drives its own conversation until it declares itself finished, and is then graded by running a test suite it was never allowed to see.


```bash
LLAMA_EVAL_CACHE=/tmp/llm-eval-cache llm-eval \
  -server http://192.168.4.33:8080/v1  \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -dataset agentic \
  -dataset-source ./testdata/fix/test-sacb-agentic.parquet \
  -agentic-transcripts ./results/transcripts \
  -output ./results/
```

## Code (HumanEval, ClassEval)

ClassEval: A Manually-Crafted Benchmark for Evaluating LLMs on Class-level Code Generation (100 tasks)

```bash
llm-eval -server http://192.168.4.33:8080/v1  \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -dataset classeval \
  -dataset-source ./testdata/fix/classeval.parquet \
  -output ./results/
```

Humaneval: Released by OpenAI includes 164 programming problems with a function sig- nature, docstring, body, and several unit tests. (164 problems)

```bash
llm-eval -server http://192.168.4.33:8080/v1  \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -dataset humaneval \
  -dataset-source ./testdata/fix/humaneval.parquet \
  -output ./results/
```

## aime2026

AIME 2026: evaluation benchmark made up of 30 math competition problems.

```bash
 ./llm-eval -server http://192.168.4.33:8000/v1 \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -judge-server http://192.168.4.24:9999/v1 \
  -grader-type llm \
  -grader-model local-llm \
  -dataset aime2026 \
  -dataset-source ./testdata/fix/aime2026.parquet \
  -output ./results/
```

## gpqa

GPQA (Graduate-Level Google-Proof Q&A): evaluation made up of challenging four-option multiple-choice questions in biology, physics, and chemistry created to test advanced LLM reasoning

```bash
./llm-eval  -server http://192.168.4.33:8000/v1 \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -judge-server http://192.168.4.24:9999/v1 \
  -grader-type llm \
  -grader-model local-llm \
  -dataset gpqa \
  -dataset-source ./testdata/fix/gpqa.parquet \ 
  -output ./results/
```

## gsm8k

GSM8K (Grade School Math 8K): around 8.5K human-written grade school math word problems to test multi-step mathematical reasoning in LLMs

```bash
  ./llm-eval -server http://192.168.4.33:8000/v1 \
  -model Qwen/Qwen4-35B-A3B-FP8 \
  -judge-server http://192.168.4.24:9999/v1 \
  -grader-type llm \
  -grader-model local-llm \
  -dataset gsm8k \
  -dataset-source ./testdata/fix/gsm8k.parquet \
  -limit 5 \
  -output ./results/
 ``` 
