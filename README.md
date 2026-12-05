# OpenVINO MTP on Intel GPUs: practical benchmarks

Reproducible benchmarks of **multi-token prediction (MTP) speculative decoding** in
[OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) 2026.5.0, run on consumer Intel
hardware (an Arc B580 discrete GPU, an Arc 140T integrated GPU, and a desktop CPU), plus a small
synthetic quality check that asks the question speed numbers never answer: *is the faster model
actually the better choice?*

**Read the full write-up:** [eehlss.dev/2026/12/05/openvino-mtp-intel-arc-benchmark](https://eehlss.dev/2026/12/05/openvino-mtp-intel-arc-benchmark/)

Published by [ALAFIAAI](https://alafiaai.io) - Dr. Emeka Patrick Chukwuka. The article is also archived in this repo at [`blog/openvino-mtp-intel-gpus.md`](blog/openvino-mtp-intel-gpus.md).

> All prompts and test items are synthetic. No real personal, patient or clinical data was used.
> This is engineering benchmarking only and makes no medical claims.

## What is MTP?

Normally a language model produces one token per pass over its weights. MTP adds a tiny extra "head"
(about 71 MB for Qwen3.5-4B INT4, next to 2.4 GB of language-model weights) that guesses the next
few tokens cheaply. The full model then **verifies** the guesses in a single pass and keeps the ones
it agrees with. Several tokens can be accepted per pass, so decoding gets faster, and because the
full model checks every token the output stays on the model's own distribution. The head ships inside the
pre-converted `OpenVINO/Qwen3.5-*-int4-ov` models (`openvino_mtp_model.xml`) and OpenVINO GenAI
detects it automatically. **K** (`num_assistant_tokens`) is how many tokens the head drafts per step.

## Headline results

Model: `OpenVINO/Qwen3.5-4B-int4-ov`, greedy decoding, 256 new tokens, six synthetic prompt types
(chat, code, math, summary, extraction, long-context), 3 runs each. Tokens/s = OpenVINO's own
generation throughput (excludes the first token). Raw data: [`results/`](results/), summary:
[`results/summary.csv`](results/summary.csv).

| Device | Plain | MTP K=1 | K=2 | **K=3** | K=4 | K=6 | K=3 speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desktop GPU: Arc B580 12 GB | 101.4 | 128.9 | 136.0 | **141.0** | 132.5 | 121.0 | 1.39x |
| Mini PC iGPU: Arc 140T (shared DDR5-5600) | 23.7 | 27.7 | 31.5 | **33.9** | 33.4 | 30.6 | 1.43x |
| Desktop CPU: Core Ultra 5 245KF * | 20.7 | - | - | **31.1** | - | - | 1.50x |

\* CPU: K=3 only, a single run per prompt type (6 runs per configuration), so treat it as indicative.

Per prompt type, K=3 gives 118-160 tok/s on the B580 against ~101 plain, and 28-39 tok/s on the
Arc 140T against ~24 plain. Math and extraction gain most (1.5-1.8x); chat gains least (1.15-1.25x).

![tokens per second by K](charts/tokps_by_k.png)

Quality (synthetic set of 31 items; see [`quality/`](quality/)):

| Model / setting | Score | Mean seconds per answer | Notes |
|---|---:|---:|---|
| Qwen3-VL-8B (OVMS) | **28.58 / 31** | 2.0 | answers directly (mean 126 tokens) |
| Qwen3.5-4B + MTP K=3, **thinking off** | 27.12 / 31 | 1.24 | 0 truncated; mean 175 tokens; 141 tok/s |
| Qwen3.5-4B plain, **thinking off** | 27.12 / 31 | 1.8 | 0 truncated; same score as MTP; 100 tok/s |
| Qwen3.5-4B + MTP K=3, thinking on (3000-token cap) | 17.5 / 31 | 12.9 | 13 of 31 truncated while still "thinking" |
| Qwen3.5-4B plain, thinking on (3000-token cap) | 16.5 / 31 | 18.5 | 14 of 31 truncated |
| Phi-4-reasoning, temperature 0 (4096 cap) | 2 / 27 | 91.7 | 25 of 27 looped until truncated |
| Phi-4-reasoning, T=0.8 / top-p 0.95 | 9.5 / 10 | 15.9 | 10-item subset |
| Phi-4-reasoning, server defaults set to the same values | 10 / 10 | 15.6 | 10-item subset |

![quality vs latency](charts/quality_vs_latency.png)

## Hardware

| Name used here | Spec |
|---|---|
| Desktop | Intel Core Ultra 5 245KF (no iGPU), 2x Intel Arc B580 12 GB (Battlemage, `xe` driver), 30 GiB RAM, Ubuntu 26.04.1, kernel 7.0. Benchmarks use one B580 (`GPU.0`). |
| Mini PC | Intel Core Ultra 9 285H, Arc 140T iGPU, 64 GB DDR5-5600 (~90 GB/s peak), Windows 11 Pro. |

Software: `openvino==2026.5.0`, `openvino-genai==2026.5.0`, `openvino-tokenizers==2026.5.0`
(OpenVINO Model Server 2026.4.0 for the Qwen3-VL and Phi-4 quality runs).

## Recommended K

* **Start with K=3.** Best or within a few percent of best on every device and most prompt types.
* **Chat and code: K=2** is slightly better; K=6 is *slower than no MTP at all* for chat (88 vs 102 tok/s on the B580).
* Highly predictable output (JSON extraction, arithmetic) tolerates bigger K (4-6), but the gain over K=3 is small.
* Acceptance rate falls steadily with K (about 0.89 at K=1, 0.71 at K=3, 0.50 at K=6 on both GPUs); beyond ~K=4 you spend more on rejected drafts than you gain.

## When MTP helps - and when it doesn't

Helps: decode-bound, memory-bandwidth-bound generation on a single stream (local chat, agents,
batch jobs with long outputs), on GPU or CPU, and structured/predictable text.

Doesn't (or can't): a prompt-processing-bound workload (long prompts, short answers); a model left in
default thinking mode, where thousands of "thought" tokens eat the speed-up (turn thinking off first);
high-concurrency serving where the batch already keeps the GPU busy; and anything where you need
byte-identical output (see caveats). No NPU support for MTP is documented.

With thinking turned off, Qwen3.5-4B + MTP K=3 scored 27.12/31 in 1.24 s per answer, close to
Qwen3-VL-8B (28.58/31 in 2.0 s) and much faster. It is a viable fast option on this set, especially
for math, logic and vision; the 8B still leads on code, JSON extraction and summaries. The 4B with
thinking left on is not a replacement for the 8B.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r bench/requirements.txt
# fetch the public model (about 3.3 GB)
hf download OpenVINO/Qwen3.5-4B-int4-ov --local-dir models/Qwen3.5-4B-int4-ov

cd bench
python bench.py --model ../models/Qwen3.5-4B-int4-ov --device GPU.0 --tag mygpu --ks=-1,1,2,3,4,6 --runs 3 --out-dir ../results
# CPU:  --device CPU --ks=-1,3 ;  second GPU: --device GPU.1

# summary CSVs + charts (needs matplotlib)
pip install -r requirements-analysis.txt && cd .. && python bench/analyze.py
```

Quality set: see [`quality/`](quality/) and [`docs/methodology.md`](docs/methodology.md).
If you add your own results file, add it to `DEVICES` in `bench/analyze.py`.

## Caveats (read these)

* Single machine per device class, one model (Qwen3.5-4B INT4), one quantization. Your hardware and driver will differ.
* Greedy MTP output is **not byte-identical** to plain output at near-ties (the speculative path batches differently and numerics differ slightly). Each configuration is deterministic from run to run (3 of 3 identical on the desktop GPU), but MTP-vs-plain identical outputs were only 3/18 to 12/18 depending on K.
* The Qwen3.5 quality runs first used the model's default **thinking mode** with a 3000-token cap. A 8000-token re-run of 15 items raised their score from 2 to 5 (of 15) but still truncated 10. We then repeated the full 31-item set with thinking **off** (`ChatHistory` + `extra_context={"enable_thinking": False}`, which prefills an empty `<think></think>` block). Both plain and MTP K=3 scored 27.12/31 with no truncation and no thinking block in any output. MTP did not change the score; it cut mean time from 1.8 s to 1.24 s. See the blog and `docs/methodology.md`.
* Quality item sets differ between some rows (31 / 27 / 10 items). 31 synthetic items are enough to show a large gap, not to rank close models.
* A 1 GB KV-cache setting failed for this linear-attention Qwen3.5 build; the default cache works.
* Throughput is OpenVINO's reported decode rate; end-to-end latency also includes time-to-first-token (about 100 ms desktop GPU, ~290 ms Arc 140T, ~4 s CPU for these prompts including the long one).
* Peak process VRAM on the B580: about 3.6 GiB plain and 4.5 GiB with MTP (3660 vs 4620 MiB).

## Layout

```
bench/        benchmark, probe, analysis scripts + requirements
results/      raw JSON per device, summary.csv, raw model outputs
quality/      synthetic eval set (items.py), scorer, runners, image generator, raw results, summary CSV
charts/       PNG charts generated by bench/analyze.py
docs/         methodology
blog/         the write-up
```

## License

Code: MIT. Results, charts and text: CC BY 4.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
