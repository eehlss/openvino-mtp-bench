#!/usr/bin/env python3
"""Smoke test: load a Qwen3.5 *-int4-ov folder with MTP on one device, generate a haiku, print metrics."""
import argparse
import time

import openvino_genai as g

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--device", default="GPU.0")
ap.add_argument("--k", type=int, default=2)
a = ap.parse_args()

sc = g.SchedulerConfig()
sc.enable_prefix_caching = False
t = time.time()
pipe = g.VLMPipeline(a.model, a.device, draft_model=g.draft_model(a.model, a.device), scheduler_config=sc)
print("load_s", round(time.time() - t, 1))
cfg = g.GenerationConfig()
cfg.max_new_tokens = 64
cfg.do_sample = False
cfg.num_assistant_tokens = a.k
r = pipe.generate("Write a short haiku about a lighthouse.", generation_config=cfg)
print(r.texts[0])
pm = r.perf_metrics
print("ttft_ms", pm.get_ttft().mean, "tok/s", pm.get_throughput().mean, "tokens", pm.get_num_generated_tokens())
ep = r.extended_perf_metrics
print("accepted", ep.get_num_accepted_tokens(), "acceptance_rate", ep.get_draft_acceptance_rate())
