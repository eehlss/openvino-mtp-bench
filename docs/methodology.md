# Methodology

## Speed benchmark (`bench/bench.py`)

* **Model:** `OpenVINO/Qwen3.5-4B-int4-ov` (INT4 weights; language model ~2.4 GB, MTP head ~71 MB). Qwen3.5 is a vision-language
  build, so `openvino_genai.VLMPipeline` is used. For MTP the draft model is `draft_model(<same folder>)`; the head is picked up from
  `openvino_mtp_model.xml`.
* **Software:** `openvino` / `openvino-genai` / `openvino-tokenizers` 2026.5.0.
* **Configurations:** `nodraft` (plain pipeline, no draft model) and `mtp_K{1,2,3,4,6}` with `num_assistant_tokens = K`. Note K=0 is
  rejected by OpenVINO when an MTP draft model is attached, so "K=0" in the charts means the plain pipeline. The MTP pipeline is built once and K
  is changed per run via `GenerationConfig`.
* **Decoding:** greedy (`do_sample=False`), `max_new_tokens=256`, prefix caching disabled so repeats do not help each other, default KV cache size.
* **Prompts:** six synthetic prompts in `bench/prompts.py`: chat, code, math, summary, extraction, long (a ~60-entry made-up village
  ledger followed by a lookup question). All fabricated.
* **Repeats:** 3 runs per prompt per configuration (CPU: 1 run, K=3 only). One untimed warm-up generation per pipeline.
* **Metrics:** `perf_metrics.get_throughput().mean` (tokens/s, decode), `get_ttft().mean` (ms), wall-clock tokens/s (`wall_tps`), and for MTP
  `get_draft_acceptance_rate()` plus accepted/drafted token counts. Peak VRAM sampled every 100 ms from `/proc/self/fdinfo` (Linux `xe` driver only).
* **Identity check:** each MTP output is compared to the plain output of the same prompt and repeat (`ident` field in the JSON).
  `identical` or `diverge@<char>/<len>`.
* **Aggregation:** `bench/analyze.py` averages `thr` over runs (and, for the "mean of all tasks" lines, over all prompts). Raw
  per-run records are in `results/*.json`, so you can re-aggregate however you like.

### Observations from the raw files

* Mean of all tasks, tokens/s: Arc B580: 101.4 plain, 141.0 at K=3 (best); Arc 140T: 23.7 plain, 33.9 at K=3 (best); CPU: 20.7 plain, 31.1 at K=3.
* Determinism: on the desktop GPU, repeated runs of the same configuration and prompt produced identical text in 36 of 36 groups.
* Plain-vs-MTP identity (desktop GPU, of 18 comparisons each): K=1 3, K=2 9, K=3 6, K=4 12, K=6 3. Arc 140T: 6, 3, 9, 12, 9.
* Time-to-first-token is similar with and without MTP (e.g. ~290 ms on the Arc 140T for both).
* Rough bandwidth sanity check (assumes the 2.38 GB of weights is read once per generated token, which MTP breaks): plain decode moves
  about 56 GB/s on the Arc 140T (~63% of DDR5-5600 dual-channel peak, ~90 GB/s) and about 240 GB/s on the B580 (~53% of its ~456 GB/s
  spec bandwidth). This is a back-of-envelope figure, not a measurement.

## Quality check (`quality/`)

* **Items:** 31 synthetic items in `quality/items.py` across seven categories: math (6), logic (5), code (5), JSON extraction (4), instruction
  following (4), summarisation (3), vision (4, four small generated images from `mkimgs.py`). Everything is invented: invented
  names, towns and institutes, arithmetic and puzzles, and simple geometric images. No real-person, patient or clinical content.
* **Scoring:** automatic and deterministic, no LLM judge. Numeric/word answers need a final `ANSWER:` line; code is executed against unit tests in a
  resource-limited subprocess; JSON is parsed and compared key by key (fractional credit); format-following is checked by rules (sentence count, word
  count, case); summaries are scored by fact coverage and a 45-word limit (half credit if too long); vision answers are matched by regex.
  Reasoning models: the text after `</think>` is scored; if the thinking block never closes (token cap hit) the item scores 0.
* **Runners:** `run_genai.py` (Qwen3.5 through GenAI, plain or MTP, greedy or sampled, optional `--no-think`) and `run_ovms.py` (OpenAI-compatible
  `/v3/chat/completions` on OpenVINO Model Server, used for Qwen3-VL-8B and Phi-4-reasoning).
* **Thinking off:** Qwen3.5's `chat_template.jinja` accepts `enable_thinking`. When it is false, the template prefills an empty
  `<think>\n\n</think>\n\n` at the start of the assistant turn (the documented Qwen no-think method). We passed a
  `ChatHistory` with `set_extra_context({"enable_thinking": False})` into `VLMPipeline.generate`. A tokenizer-only check
  confirmed the rendered prompt ends with that empty block; the default (and `enable_thinking=True`) ends with an open
  `<think>\n`. Every thinking-off output was inspected: none contained `<think>`, `</think>`, or a leading "Thinking Process".
* **Runs reported** (`quality/quality_summary.csv`):

| Run | Items | Sampling | Token cap |
|---|---|---|---|
| Qwen3-VL-8B | all 31 | greedy | not recorded (longest answer 885 tokens) |
| Qwen3.5-4B plain / MTP K=3, thinking on (default) | all 31 | greedy | 3000 |
| Qwen3.5-4B plain / MTP K=3, thinking off | all 31 | greedy, `enable_thinking=False` | 3000 |
| Qwen3.5-4B + MTP K=3, long-cap re-run | 15 (the 13 items truncated at 3000 tokens plus 2 that had passed) | greedy | 8000 |
| Qwen3.5-4B plain / MTP K=3, sampled | 10-item subset | T=0.6, top-p 0.95, top-k 20 | 6000 |
| Phi-4-reasoning, T=0 | 27 text items | T=0, top-p 1, Microsoft's recommended system prompt | 4096 |
| Phi-4-reasoning, explicit T=0.8 | 10-item subset | T=0.8, top-p 0.95 | not recorded (none truncated) |
| Phi-4-reasoning, server defaults | 10-item subset | request omits sampling; server `generation_config.json` = T 0.8, top-p 0.95, top-k 50 | not recorded (none truncated) |

* The "server defaults" run was produced with an earlier version of `run_ovms.py`; this repo's version reproduces it with `--server-defaults`.
* OVMS sampling precedence: parameters in the request override the model folder's `generation_config.json`, which overrides OVMS built-ins.
  The file is read at server start. A client that sends `temperature: 0` therefore still overrides the server defaults.

## Threats to validity

* One run of each quality configuration; sampling runs use a fixed seed.
* Item sets are not identical across all rows; compare within the same item set where possible.
* Qwen3.5 was run in default thinking mode and, in a follow-up, with thinking off via the chat-template flag above. A different
  template, sampling, or token cap can still change the score. Thinking-off was a single greedy pass per configuration.
* Qwen3-VL-8B and Phi-4-reasoning were served by OVMS, Qwen3.5 through GenAI, so latency includes different overheads.
* Small, synthetic, English-only set; it screens for large differences, not small ones.
