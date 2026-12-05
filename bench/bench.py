#!/usr/bin/env python3
"""MTP (multi-token prediction) speculative-decoding benchmark for OpenVINO GenAI.

Runs six synthetic prompt types (chat, code, math, summary, extraction, long-context) with greedy
decoding, 256 new tokens each, for a plain baseline ("nodraft") and for MTP at several draft
lengths K (num_assistant_tokens). Qwen3.5 builds are VLM builds, so VLMPipeline is used, and the MTP
draft model is the *same folder* as the target (the MTP head is auto-detected from
openvino_mtp_model.xml).

Example:
    python bench.py --model ./models/Qwen3.5-4B-int4-ov --device GPU.0 --tag desktop_gpu0 \
        --ks=-1,1,2,3,4,6 --runs 3

K = -1 means "plain run, no draft model". (K = 0 is rejected by OpenVINO with MTP.)
"""
import argparse
import glob
import json
import sys
import threading
import time

import openvino_genai as g
from prompts import PROMPTS


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to an OpenVINO Qwen3.5 *-int4-ov folder that contains openvino_mtp_model.xml")
    ap.add_argument("--device", default="GPU.0", help="OpenVINO device string, e.g. GPU.0, GPU.1, CPU")
    ap.add_argument("--tag", required=True, help="label used in output file names")
    ap.add_argument("--ks", default="-1,1,2,3,4,6", help="comma list of K values; -1 = plain baseline")
    ap.add_argument("--runs", type=int, default=3, help="repetitions per prompt")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default=".", help="where results_<tag>.json and outputs_<tag>.json are written")
    ap.add_argument("--vram-pdev", default=None,
                    help="Linux/xe only: PCI address of the GPU (e.g. 0000:04:00.0) to sample peak VRAM from /proc/self/fdinfo")
    return ap.parse_args()


def vram_mib(pdev):
    """Total VRAM (MiB) used by this process on the xe-driver GPU at PCI address `pdev`."""
    best = 0
    for f in glob.glob("/proc/self/fdinfo/*"):
        try:
            d = dict(l.split(":", 1) for l in open(f).read().splitlines() if ":" in l)
            if d.get("drm-driver", "").strip() == "xe" and d["drm-pdev"].strip() == pdev:
                best = max(best, int(d["drm-total-vram0"].split()[0]) // 1024)
        except Exception:
            pass
    return best


def main():
    a = parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    peak, stop = [0], [False]
    if a.vram_pdev:
        def sampler():
            while not stop[0]:
                peak[0] = max(peak[0], vram_mib(a.vram_pdev))
                time.sleep(0.1)
        threading.Thread(target=sampler, daemon=True).start()

    res, outs = [], {}

    def run(pipe, label, k):
        cfg = g.GenerationConfig()
        cfg.max_new_tokens = a.max_tokens
        cfg.do_sample = False                      # greedy
        if k is not None:
            cfg.num_assistant_tokens = k
        pipe.generate("Say hello.", generation_config=cfg)  # warm-up (kernel compile)
        for name, prompt in PROMPTS.items():
            for r in range(a.runs):
                t = time.time()
                out = pipe.generate(prompt, generation_config=cfg)
                wall = time.time() - t
                pm = out.perf_metrics
                n = pm.get_num_generated_tokens()
                rec = dict(cfg=label, K=k, task=name, run=r, ntok=n,
                           ttft_ms=pm.get_ttft().mean, thr=pm.get_throughput().mean,
                           wall_tps=n / wall, inp=pm.get_num_input_tokens(), peak_vram_mib=peak[0])
                if k is not None:
                    ep = out.extended_perf_metrics
                    try:
                        rec.update(acc=ep.get_num_accepted_tokens(), drafted=ep.get_num_draft_tokens(),
                                   acc_rate=ep.get_draft_acceptance_rate())
                    except Exception as e:
                        rec["acc_err"] = str(e)[:80]
                res.append(rec)
                outs[(label, name, r)] = out.texts[0]
                print(json.dumps(rec), flush=True)

    sc = g.SchedulerConfig()
    sc.enable_prefix_caching = False   # keep runs independent of each other
    # NOTE: do not set a tiny cache_size (a 1 GB cache failed for the linear-attention Qwen3.5 build); use the default.

    if -1 in ks:
        p = g.VLMPipeline(a.model, a.device, scheduler_config=sc)
        run(p, "nodraft", None)
        del p
    mtp_ks = [k for k in ks if k >= 0]
    if mtp_ks:
        d = g.draft_model(a.model, a.device)
        p = g.VLMPipeline(a.model, a.device, draft_model=d, scheduler_config=sc)
        for k in mtp_ks:
            run(p, f"mtp_K{k}", k)
    stop[0] = True

    # Compare every MTP output against the plain baseline output for the same prompt/run.
    ref_label = "nodraft" if -1 in ks else "mtp_K0"
    ident = {}
    for (label, name, r), t in outs.items():
        if label == ref_label:
            continue
        ref = outs.get((ref_label, name, r))
        if ref is None:
            continue
        if t == ref:
            ident[(label, name, r)] = "identical"
        else:
            i = next((j for j, (x, y) in enumerate(zip(t, ref)) if x != y), min(len(t), len(ref)))
            ident[(label, name, r)] = f"diverge@{i}/{len(ref)}"

    import os
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"res": res, "ident": {"|".join(map(str, k)): v for k, v in ident.items()}, "peak": peak[0]},
              open(os.path.join(a.out_dir, f"results_{a.tag}.json"), "w"))
    json.dump({"|".join(map(str, k)): v for k, v in outs.items()},
              open(os.path.join(a.out_dir, f"outputs_{a.tag}.json"), "w"))
    print("DONE peak_vram_mib", peak[0])


if __name__ == "__main__":
    sys.exit(main())
