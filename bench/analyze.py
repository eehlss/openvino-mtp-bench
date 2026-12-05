#!/usr/bin/env python3
"""Build results/summary.csv, quality/quality_summary.csv and the PNG charts from the raw JSON files.

    python bench/analyze.py          (needs matplotlib + numpy; run from the repo root)
"""
import collections
import csv
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICES = [
    ("desktop_arcb580_gpu", "Desktop - Arc B580 12GB (GPU.0)", "results/desktop_arcb580_gpu_results.json"),
    ("minipc_arc140t_gpu", "Mini PC - Arc 140T iGPU (shared DDR5-5600)", "results/minipc_arc140t_gpu_results.json"),
    ("desktop_cpu", "Desktop - Core Ultra 5 245KF (CPU)", "results/desktop_cpu_results.json"),
]
TASKS = ["chat", "code", "math", "summary", "extraction", "long"]
KS = [("nodraft", 0, "plain"), ("mtp_K1", 1, "K=1"), ("mtp_K2", 2, "K=2"), ("mtp_K3", 3, "K=3"), ("mtp_K4", 4, "K=4"), ("mtp_K6", 6, "K=6")]


def load(p):
    return json.load(open(os.path.join(ROOT, p)))


def mean(v):
    return st.mean(v) if v else float("nan")


# ---------------------------------------------------------------- speed summary CSV + chart
rows, data = [], {}
for key, label, path in DEVICES:
    d = load(path)
    R = d["res"]
    ident = collections.defaultdict(lambda: [0, 0])
    for k, v in d["ident"].items():
        c = k.split("|")[0]
        ident[c][0] += v == "identical"
        ident[c][1] += 1
    for cfg, k, _ in KS:
        sub = [r for r in R if r["cfg"] == cfg]
        if not sub:
            continue
        for task in TASKS + ["ALL"]:
            s = [r for r in sub if task == "ALL" or r["task"] == task]
            thr = [r["thr"] for r in s]
            acc = [r["acc_rate"] for r in s if "acc_rate" in r]
            data[(key, cfg, task)] = mean(thr)
            rows.append(dict(device=key, config=cfg, K=k if cfg != "nodraft" else "", task=task, n=len(s),
                             tok_s_mean=round(mean(thr), 2), tok_s_min=round(min(thr), 2), tok_s_max=round(max(thr), 2),
                             ttft_ms_mean=round(mean([r["ttft_ms"] for r in s]), 1),
                             acceptance_rate=round(mean(acc), 3) if acc else "",
                             identical_to_plain=(f"{ident[cfg][0]}/{ident[cfg][1]}" if (task == "ALL" and cfg != "nodraft") else "")))
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results/summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

os.makedirs(os.path.join(ROOT, "charts"), exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (key, label, _) in zip(axes, DEVICES):
    cfgs = [c for c in KS if (key, c[0], "ALL") in data]
    xs = [c[1] for c in cfgs]
    for task in TASKS:
        ax.plot(xs, [data[(key, c[0], task)] for c in cfgs], marker="o", lw=1, alpha=.5, label=task)
    ax.plot(xs, [data[(key, c[0], "ALL")] for c in cfgs], marker="o", lw=3, color="black", label="mean of all tasks")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("draft length K  (0 = plain, no MTP)")
    ax.set_xticks(xs)
    ax.grid(alpha=.3)
axes[0].set_ylabel("generation speed (tokens/s)")
axes[0].legend(fontsize=8)
fig.suptitle("Qwen3.5-4B INT4, greedy, 256 new tokens: speed vs MTP draft length K", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "charts/tokps_by_k.png"), dpi=140)
plt.close(fig)

# speedup of K=3 by task
fig, ax = plt.subplots(figsize=(9, 4.4))
wd = 0.27
for i, (key, label, _) in enumerate(DEVICES):
    vals = [data[(key, "mtp_K3", t)] / data[(key, "nodraft", t)] for t in TASKS + ["ALL"]]
    ax.bar([x + (i - 1) * wd for x in range(len(vals))], vals, wd, label=label)
ax.axhline(1, color="k", lw=1)
ax.set_xticks(range(len(TASKS) + 1)); ax.set_xticklabels(TASKS + ["mean"])
ax.set_ylabel("speed-up vs plain (x)"); ax.set_title("MTP K=3 speed-up by prompt type")
ax.set_ylim(0, 2.2); ax.legend(fontsize=8, ncol=1); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "charts/speedup_k3_by_task.png"), dpi=140); plt.close(fig)

# acceptance rate by K (desktop GPU and mini PC)
fig, ax = plt.subplots(figsize=(6.5, 4))
for key, label, _ in DEVICES[:2]:
    pts = [(k, [r["acceptance_rate"] for r in rows if r["device"] == key and r["config"] == c and r["task"] == "ALL"][0]) for c, k, _ in KS[1:]]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=label)
ax.set_xlabel("draft length K"); ax.set_ylabel("draft acceptance rate"); ax.set_ylim(0, 1)
ax.set_title("Longer drafts get accepted less often"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "charts/acceptance_by_k.png"), dpi=140); plt.close(fig)

# ---------------------------------------------------------------- quality summary CSV + chart
QUAL = [
    ("Qwen3-VL-8B (OVMS, non-thinking)", "res_qwen3vl", "all 31 items", "greedy", "not recorded (longest answer 885 tokens)"),
    ("Qwen3.5-4B plain (GenAI)", "res_q35_k0", "all 31 items", "greedy", 3000),
    ("Qwen3.5-4B + MTP K=3 (GenAI)", "res_q35_k3", "all 31 items", "greedy", 3000),
    ("Qwen3.5-4B + MTP K=3, thinking off (GenAI)", "res_q35_k3_nothink", "all 31 items", "greedy, enable_thinking=False", 3000),
    ("Qwen3.5-4B plain, thinking off (GenAI)", "res_q35_k0_nothink", "all 31 items", "greedy, enable_thinking=False", 3000),
    ("Qwen3.5-4B + MTP K=3, 8000-token cap (re-run of 15 items)", "res_q35_k3_long", "15 items", "greedy", 8000),
    ("Qwen3.5-4B plain, sampled", "res_q35_k0_samp", "10-item subset", "T=0.6 top_p=0.95 top_k=20", 6000),
    ("Qwen3.5-4B + MTP K=3, sampled", "res_q35_k3_samp", "10-item subset", "T=0.6 top_p=0.95 top_k=20", 6000),
    ("Phi-4-reasoning, temperature 0", "res_phi4", "27 text items", "T=0, top_p=1", 4096),
    ("Phi-4-reasoning, T=0.8 top_p=0.95 (explicit)", "res_phi4_t08", "10-item subset", "T=0.8 top_p=0.95", "not recorded (longest answer 1971 tokens, none truncated)"),
    ("Phi-4-reasoning, server defaults (T=0.8 top_p=0.95 top_k=50)", "res_phi4_default", "10-item subset", "server generation_config", "not recorded (longest answer 1580 tokens, none truncated)"),
]
qrows, qd = [], {}
for name, f, items, sampling, cap in QUAL:
    R = json.load(open(os.path.join(ROOT, f"quality/results/{f}.json")))
    n = len(R)
    sc = sum(r["score"] for r in R)
    cats = collections.defaultdict(float)
    for r in R:
        cats[r["cat"]] += r["score"]
    trunc = sum(bool(r.get("truncated")) for r in R)
    qd[f] = (name, sc, n, mean([r["lat"] for r in R]))
    qrows.append(dict(model_config=name, file=f"{f}.json", item_set=items, sampling=sampling, max_new_tokens=cap, n_items=n,
                      score=round(sc, 2), score_pct=round(100 * sc / n, 1), truncated_items=trunc,
                      mean_latency_s=round(mean([r["lat"] for r in R]), 1), mean_completion_tokens=round(mean([r["ctoks"] for r in R])),
                      mean_tok_s=round(mean([r["tps"] for r in R]), 1),
                      by_category="; ".join(f"{k}={v:g}" for k, v in cats.items())))
with open(os.path.join(ROOT, "quality/quality_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(qrows[0].keys()))
    w.writeheader(); w.writerows(qrows)

fig, ax = plt.subplots(figsize=(9, 5.8))
pts = [("res_qwen3vl", "o", "tab:green", "Qwen3-VL-8B (31 items)"),
       ("res_q35_k3_nothink", "P", "tab:olive", "Qwen3.5-4B + MTP K=3, thinking off (31)"),
       ("res_q35_k0_nothink", "P", "tab:cyan", "Qwen3.5-4B plain, thinking off (31)"),
       ("res_q35_k0", "s", "tab:blue", "Qwen3.5-4B plain, thinking on (31)"),
       ("res_q35_k3", "s", "tab:orange", "Qwen3.5-4B + MTP K=3, thinking on (31)"),
       ("res_phi4", "^", "tab:red", "Phi-4-reasoning T=0 (27 text items)"),
       ("res_phi4_t08", "^", "tab:purple", "Phi-4-reasoning T=0.8 (10-item subset)"),
       ("res_q35_k3_samp", "D", "tab:gray", "Qwen3.5-4B + MTP, sampled (10-item subset)")]
for f, m, c, lab in pts:
    name, sc, n, lat = qd[f]
    ax.scatter(lat, 100 * sc / n, s=120, marker=m, color=c, label=lab, edgecolor="k")
ax.set_xscale("log"); ax.set_xlabel("mean seconds per answer (log scale)"); ax.set_ylabel("score (% of items)")
ax.set_ylim(0, 105); ax.grid(alpha=.3, which="both")
ax.set_title("Synthetic eval: quality vs latency (top-left is best)\nitem sets differ between points - see quality/quality_summary.csv", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "charts/quality_vs_latency.png"), dpi=140); plt.close(fig)
print("ok")
