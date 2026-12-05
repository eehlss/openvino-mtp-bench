#!/usr/bin/env python3
"""Run the synthetic eval set directly through OpenVINO GenAI (VLMPipeline), plain or with MTP.

Example:
    python run_genai.py --model ./models/Qwen3.5-4B-int4-ov --k 3 --tag q35_k3 --subset all --max-tokens 3000
    python run_genai.py --model ... --k 0 --tag q35_k0 ...          # plain (no draft model)
    python run_genai.py --model ... --k 3 --sample --tag q35_k3_samp --subset subset --max-tokens 6000

--sample switches from greedy to temperature 0.6 / top-p 0.95 / top-k 20 (seed 1).
--no-think disables Qwen3.5 thinking mode: a ChatHistory is passed with
extra_context={"enable_thinking": False}, which makes the model's chat template prefill an empty
<think></think> block (the documented no-think method). Verify that outputs contain no thinking block.
Items that hit the token cap before closing the </think> block are scored 0 and flagged truncated.
"""
import argparse
import glob
import json
import threading
import time

import numpy as np
import openvino as ov
import openvino_genai as g
from items import ITEMS, final_text

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--device", default="GPU.0")
ap.add_argument("--k", type=int, required=True, help="MTP draft length; 0 = plain run without a draft model")
ap.add_argument("--tag", required=True)
ap.add_argument("--subset", choices=["all", "subset"], default="all", help="'subset' = the 16-item subset used for the quick checks")
ap.add_argument("--max-tokens", type=int, default=3000)
ap.add_argument("--ids", default="", help="comma list of item ids (applied on top of --subset)")
ap.add_argument("--sample", action="store_true", help="sampling (T=0.6, top_p=0.95, top_k=20) instead of greedy")
ap.add_argument("--no-think", action="store_true", help="disable thinking via ChatHistory extra_context enable_thinking=False")
ap.add_argument("--vram-pdev", default=None, help="Linux/xe only: PCI address to sample peak VRAM from")
a = ap.parse_args()

SUB = None if a.subset == "all" else {"m1", "m3", "m5", "l1", "l3", "l4", "c1", "c2", "c4", "j1", "j3", "i1", "i3", "s1", "v1", "v3"}
IDS = set(a.ids.split(",")) if a.ids else None

peak, stop = [0], [False]
if a.vram_pdev:
    def vram():
        t = 0
        for f in glob.glob("/proc/self/fdinfo/*"):
            try:
                d = dict(l.split(":", 1) for l in open(f).read().splitlines() if ":" in l)
                if d.get("drm-driver", "").strip() == "xe" and d["drm-pdev"].strip() == a.vram_pdev:
                    t = max(t, int(d["drm-total-vram0"].split()[0]) // 1024)
            except Exception:
                pass
        return t
    def samp():
        while not stop[0]:
            peak[0] = max(peak[0], vram()); time.sleep(0.1)
    threading.Thread(target=samp, daemon=True).start()

sc = g.SchedulerConfig()
sc.enable_prefix_caching = False
if a.k > 0:
    pipe = g.VLMPipeline(a.model, a.device, draft_model=g.draft_model(a.model, a.device), scheduler_config=sc)
else:
    pipe = g.VLMPipeline(a.model, a.device, scheduler_config=sc)

cfg = g.GenerationConfig()
cfg.max_new_tokens = a.max_tokens
cfg.do_sample = False
if a.sample:
    cfg.do_sample = True; cfg.temperature = 0.6; cfg.top_p = 0.95; cfg.top_k = 20; cfg.rng_seed = 1
if a.k > 0:
    cfg.num_assistant_tokens = a.k

out = []
for it in ITEMS:
    if SUB and it["id"] not in SUB:
        continue
    if IDS and it["id"] not in IDS:
        continue
    kw = {}
    if it["image"]:
        kw["image"] = ov.Tensor(np.load(it["image"].replace(".png", ".npy"))[None])
    if a.no_think:
        hist = g.ChatHistory()
        hist.append({"role": "user", "content": it["prompt"]})
        hist.set_extra_context({"enable_thinking": False})
        prompt = hist
    else:
        prompt = it["prompt"]
    t = time.time()
    r = pipe.generate(prompt, generation_config=cfg, **kw)
    lat = time.time() - t
    txt = r.texts[0]
    pm = r.perf_metrics
    n = pm.get_num_generated_tokens()
    ft, closed = final_text(txt)
    trunc = n >= a.max_tokens - 1
    score = it["check"](ft) if closed or "</think>" in txt else 0.0
    rec = dict(id=it["id"], cat=it["cat"], score=score, ctoks=n, ptoks=pm.get_num_input_tokens(), lat=round(lat, 2),
               tps=round(n / lat, 1), thr=round(pm.get_throughput().mean, 1), truncated=trunc,
               thinking_closed=closed, has_think_open=("<think>" in txt), has_think_close=("</think>" in txt),
               starts_thinking_process=txt.lstrip().startswith("Thinking Process"), peak_vram_mib=peak[0], text=txt)
    if a.k > 0:
        try:
            rec["acc_rate"] = round(r.extended_perf_metrics.get_draft_acceptance_rate(), 3)
        except Exception:
            pass
    out.append(rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "text"}), flush=True)
    json.dump(out, open(f"res_{a.tag}.json", "w"))
stop[0] = True
print("DONE peak_vram_mib", peak[0])
