---
title: "Faster local LLMs on Intel GPUs with OpenVINO MTP: what we measured, and what surprised us"
description: "We benchmarked multi-token prediction (MTP) speculative decoding in OpenVINO GenAI 2026.5 on an Arc B580, an Arc 140T iGPU and a desktop CPU, then checked quality with thinking on and off. Scripts, raw data and charts included."
date: 2026-12-05
author: "Dr. Emeka Patrick Chukwuka, ALAFIAAI"
tags: [openvino, intel-arc, local-llm, speculative-decoding, mtp, benchmarking, qwen, phi-4]
canonical_url: https://eehlss.dev/2026/12/05/openvino-mtp-intel-arc-benchmark/
---

> Originally published at [eehlss.dev](https://eehlss.dev/2026/12/05/openvino-mtp-intel-arc-benchmark/). This copy is kept in the repo for reference.

# Faster local LLMs on Intel GPUs with OpenVINO MTP: what we measured, and what surprised us

A quick speed test can make a model look great and still steer you to the wrong choice. We found this out in a small way while testing
**multi-token prediction (MTP)** in OpenVINO, so we wrote up what we measured, how to repeat it, and where the numbers can mislead.

The short version: on three different Intel setups MTP made a 4B-parameter model **1.4-1.5x faster** with one flag. Left in
its default thinking mode, that 4B still lost a quality check to a slower-on-paper 8B that simply answered. With thinking
turned off, the same 4B + MTP scored almost as well as the 8B and was slightly faster. Speed helps; the chat template matters more.

Everything here (scripts, raw JSON, charts, the synthetic test set) is in the repo: [github.com/eehlss/openvino-mtp-bench](https://github.com/eehlss/openvino-mtp-bench).
All prompts and test items are synthetic; no real personal or clinical data was involved.

## What MTP is, in plain words

A language model writes one token at a time, and each token needs a full pass over the model's weights. On most local hardware that
pass is limited by **memory bandwidth**, not compute. The chip spends its time waiting for weights to arrive.

MTP adds a small extra "head" to the model that guesses the next few tokens cheaply. The full model then checks all the guesses in one
pass and keeps the ones it agrees with. If it accepts three tokens, you got three tokens for roughly the price of one pass. Because the big
model verifies everything, you are not swapping in a weaker model; you are changing how the work is scheduled.

The knob is **K**: how many tokens the head drafts each step. Too small and you leave speed on the table. Too large and you waste
work on guesses that get rejected.

OpenVINO GenAI 2026.5 supports this for the pre-converted `OpenVINO/Qwen3.5-*-int4-ov` models. The head (about 71 MB next to 2.4 GB of
language-model weights for the 4B) ships in the folder as `openvino_mtp_model.xml`, and the library finds it on its own.

## The setup

| Machine | Hardware |
|---|---|
| Desktop | Core Ultra 5 245KF (no iGPU) + 2x Arc B580 12 GB, Ubuntu 26.04 |
| Mini PC | Core Ultra 9 285H, Arc 140T iGPU, 64 GB DDR5-5600, Windows 11 |

Model: `Qwen3.5-4B-int4-ov`. Software: `openvino` and `openvino-genai` 2026.5.0. Greedy decoding, 256 new tokens, six synthetic prompt
types (chat, code, math, summary, JSON extraction and a long-context lookup), three runs each, K from 1 to 6, plus a plain run with no draft
model. The desktop benchmark used one B580. The CPU run was K=3 only with a single pass per prompt, so we treat it as indicative.

## Results

| Device | Plain (tok/s) | Best K | At best K | Speed-up |
|---|---:|---:|---:|---:|
| Arc B580 12 GB | 101.4 | 3 | 141.0 | 1.39x |
| Arc 140T iGPU | 23.7 | 3 | 33.9 | 1.43x |
| Core Ultra 5 245KF (CPU) | 20.7 | 3 (only K tested) | 31.1 | 1.50x |

![Tokens per second by K for each device](../charts/tokps_by_k.png)

Per prompt type the spread is bigger than the average suggests. On the B580, K=3 reached 160 tok/s on math and about 118 on chat, against
about 101 plain. Predictable text (arithmetic, JSON extraction) gains the most, around 1.5-1.8x. Open-ended chat gains the least,
around 1.15-1.25x.

![Speed-up at K=3 by prompt type](../charts/speedup_k3_by_task.png)

## The surprises

### 1. The integrated GPU is limited by its memory, not its shader count

The Arc 140T runs the same 4B model at **23.7 tok/s plain, about a quarter of the B580's 101**. The 140T shares ordinary DDR5-5600 with the
CPU (roughly 90 GB/s peak); the B580 has its own VRAM at about 456 GB/s. A rough check puts the 140T at about 56 GB/s, already near its ceiling.

The **relative** gain from MTP was about the same on both (1.43x vs 1.39x). MTP doesn't widen the bus, but it spends less of it per token — one of
the few free speedups on an iGPU mini PC.

### 2. K has a sweet spot, and K=6 can make things worse

Draft acceptance falls steadily as K grows: about 0.89 at K=1, 0.71 at K=3 and 0.50 at K=6 on both GPUs. Throughput peaks at K=3
(or K=2 for chat and code) and then drops. For chat on the B580, **K=6 ran at 88 tok/s, slower than the 102 tok/s with MTP off**.
On the 140T the same prompt dropped from 23.9 to 22.0 tok/s.

![Draft acceptance rate by K](../charts/acceptance_by_k.png)

Our default: **K=3**, or K=2 if the workload is mostly conversation or code.

### 3. Output with MTP is not byte-identical to plain output

With greedy decoding you might expect identical text either way. We didn't get it: only 3 to 12 of 18 comparisons per K matched the plain output
exactly on the desktop GPU, usually at near-ties where the batched verification path tipped a different way. Each configuration was perfectly
repeatable (36 of 36 repeat groups identical). If you need exact reproducibility against a baseline, pin K and compare MTP to MTP.

### 4. A fast model that thinks can lose to a slower model that answers — until you turn thinking off

To check that speed wasn't costing quality, we wrote a **31-item synthetic eval**: math, logic, code (run against unit tests), JSON extraction, formatting rules,
summaries and four generated images. Scoring is automatic, with no LLM judge.

| Model | Score | Seconds per answer |
|---|---:|---:|
| Qwen3-VL-8B | **28.58 / 31** | 2.0 |
| Qwen3.5-4B + MTP K=3, **thinking off** | 27.12 / 31 | 1.24 |
| Qwen3.5-4B plain, **thinking off** | 27.12 / 31 | 1.8 |
| Qwen3.5-4B + MTP K=3, thinking on | 17.5 / 31 | 12.9 |
| Qwen3.5-4B plain, thinking on | 16.5 / 31 | 18.5 |

![Quality vs latency](../charts/quality_vs_latency.png)

MTP did its job either way: with thinking on, the 4B decoded at about 141 tok/s against about 100 plain, and per-answer time fell from 18.5 s to 12.9 s
without lowering the score. But Qwen3.5 defaults to **thinking mode**, and under a 3000-token cap 13 of 31 answers were cut off mid-thought
(a later 8000-token re-run of 15 items only raised their score from 2 to 5, with 10 still truncated). The 8B model, which answers directly, averaged
about 126 tokens per reply and was never truncated.

We then repeated the full 31-item set with thinking **off**, using OpenVINO GenAI's `ChatHistory` and
`extra_context={"enable_thinking": False}`. That is the documented Qwen3.5 method: the chat template prefills an empty
`<think></think>` block so the model starts the answer immediately. Every output was checked; none contained a thinking block, and none
hit the 3000-token cap. The score jumped to **27.12 / 31** for both plain and MTP. Mean time fell to 1.8 s plain and **1.24 s with MTP K=3**,
which is faster than the 8B's 2.0 s. Decode speed with thinking off stayed about 141 tok/s at K=3 and 100 tok/s plain, and MTP did not
change the score.

That does not make the 4B a drop-in replacement for the 8B. On this set the 4B with thinking off actually won one math item the 8B missed,
and matched it on logic and all four images. The 8B still led on code (5/5 vs 4/5), JSON extraction (3.8 vs 3.05) and summaries (2.8 vs 2.07).
The honest recommendation: **Qwen3.5-4B + MTP with thinking off is a viable fast option**; keep Qwen3-VL-8B when you want the slightly
higher quality, especially for code and structured extraction. Leave thinking on only when you have a much larger token budget and
you actually want the chain of thought. And measure answers per minute, not just tokens per second: thinking-on spent about 1,800 tokens
on tasks the others finished in 175 or 126.

### 5. Phi-4-reasoning at temperature 0 loops

We also checked Phi-4-reasoning served through OpenVINO Model Server. At temperature 0 it scored **2 of 27**: 25 of 27 answers ran to the 4096-token
cap, stuck in repetitive reasoning, at about 92 seconds each. With temperature 0.8 and top-p 0.95 (Microsoft's recommended settings) a 10-item subset
scored 9.5 of 10 at about 16 seconds; setting those as the server defaults in `generation_config.json` then scored 10 of 10. Easy to miss:
many clients send `temperature: 0`, and **a request's own value overrides the server default**. Check what your client sends.

## Try it yourself

```bash
pip install openvino==2026.5.0 openvino-genai==2026.5.0 openvino-tokenizers==2026.5.0
hf download OpenVINO/Qwen3.5-4B-int4-ov --local-dir Qwen3.5-4B-int4-ov
```

```python
import openvino_genai as ov_genai

model = "Qwen3.5-4B-int4-ov"
device = "GPU.0"                       # or "CPU"

sched = ov_genai.SchedulerConfig()
sched.enable_prefix_caching = False    # keep benchmark runs independent
                                       # (don't set a tiny cache_size: 1 GB failed for this build)

# Qwen3.5 is a VLM build -> VLMPipeline. The MTP head is in the same folder.
draft = ov_genai.draft_model(model, device)
pipe = ov_genai.VLMPipeline(model, device, draft_model=draft, scheduler_config=sched)

cfg = ov_genai.GenerationConfig()
cfg.max_new_tokens = 256
cfg.num_assistant_tokens = 3           # K
out = pipe.generate("Explain speculative decoding in two sentences.", generation_config=cfg)

print(out.texts[0])
print("tok/s:", out.perf_metrics.get_throughput().mean)
print("acceptance:", out.extended_perf_metrics.get_draft_acceptance_rate())

# Turn thinking off (recommended for this model on short tasks):
hist = ov_genai.ChatHistory()
hist.append({"role": "user", "content": "Explain speculative decoding in two sentences."})
hist.set_extra_context({"enable_thinking": False})
out = pipe.generate(hist, generation_config=cfg)
```

Notes: K=0 is rejected when an MTP draft model is attached, so benchmark "no MTP" by building a pipeline without `draft_model`.
`bench/bench.py` runs the speed sweep; `bench/analyze.py` rebuilds the CSV and charts; `quality/run_genai.py --no-think` repeats the quality set.

## When to use it

**Yes:** local chat, agents and batch jobs on a single stream where decoding speed is what you feel, especially on iGPU mini PCs and CPUs. Try K=3.
Structured or predictable output benefits most. For Qwen3.5, turn thinking off unless you have a reason to leave it on; that is what made the 4B
competitive on our quality set.

**Be careful:** long prompts with short answers (MTP speeds up decoding, not prompt processing); busy multi-user servers already kept full by batching;
anything needing byte-identical output; and choices made on tok/s alone or on a thinking-mode model with a tight token cap.

## Limits of this study

One machine per device class, one model and one quantization. The 31-item synthetic set can show a large gap but can't rank close models, and a few rows
use different item subsets. Thinking-off and the CPU speed result were single passes. Treat the numbers as a starting point and run the scripts on your
own hardware; the raw JSON is in the repo.

---

*Code is MIT; results, charts and text are CC BY 4.0. Repo: [github.com/eehlss/openvino-mtp-bench](https://github.com/eehlss/openvino-mtp-bench). Dr. Emeka Patrick Chukwuka is the founder of ALAFIAAI.*
