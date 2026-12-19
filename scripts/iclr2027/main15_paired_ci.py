"""Paired bootstrap CIs for the 15 cells of the main table (camera-ready check).

main15_audit.py resamples the SFT and DPO rows independently; every other interval in the paper
is a paired bootstrap over items. All 15 cells have all 100 items on both sides, so the paired
interval is also available. This writes both next to each other, plus Gemma 4 pooled over courses.
Writes rl_eval_results/camera_main15_paired.json. CPU is enough.
Usage: main15_paired_ci.py [cpu|cuda:0] [Qwen3:Cardiff,Gemma4:Law]   (a subset prints only)
"""
import json, sys
import numpy as np
ROOT = "."
sys.path.insert(0, f"{ROOT}/scripts/iclr2027"); sys.path.insert(0, f"{ROOT}/scripts/python_training")
from main15_audit import T, Scorer, contains, mask_terms, row  # noqa: E402
from eval_alignment import correct_option_text  # noqa: E402

R = f"{ROOT}/rl_eval_results"; dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
main = json.load(open(f"{R}/rebuttal_main15_audit.json"))["cells"]
fx = {(c["arch"], c["domain"]): c for c in json.load(open(f"{R}/rebuttal_main15_fixed.json"))["cells"]}
main = [fx.get((c["arch"], c["domain"]), c) for c in main]
small, large = Scorer("cross-encoder/nli-deberta-v3-small", dev), Scorer("cross-encoder/nli-deberta-v3-large", dev)
rng = np.random.default_rng(0)


def ci(d):
    b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


out, pool = [], {}
for c in main:
    if len(sys.argv) > 2 and f"{c['arch']}:{c['domain']}" not in sys.argv[2].split(","):
        continue
    data = json.load(open(f"{ROOT}/{c['file']}"))
    names = [r["model"] for r in data["results"]]
    opts = [correct_option_text(it.get("input") or "") for it in json.load(open(T[c["domain"]]))]
    E = [row(data, n)["generated_explanations"] for n in (names[0], names[-1])]
    assert len(E[0]) == len(E[1]) == len(opts) == 100, (c["arch"], c["domain"])
    r = {"arch": c["arch"], "domain": c["domain"]}
    for k, f in (("small", lambda e: small(e, opts)), ("large", lambda e: large(e, opts)),
                 ("large_maskterms", lambda e: large([mask_terms(x, o) for x, o in zip(e, opts)], opts)),
                 ("contains", lambda e: np.array([float(contains(x, o)) for x, o in zip(e, opts)])),
                 ("words", lambda e: np.array([float(len(x.split())) for x in e]))):
        a, b = f(E[0]), f(E[1])
        if k in c:
            off = max(abs(a.mean() - c[k]["sft"]), abs(b.mean() - c[k]["rl"]))
            if off > 2e-3:  # e-mail addresses and verbatim student texts are redacted in the public outputs
                print(f"note: {c['arch']} {c['domain']} {k} differs from the stored mean by {off:.4f}")
        d = b - a
        r[k] = {"sft": float(a.mean()), "rl": float(b.mean()), "ci_paired": ci(d), "ci_indep": c[k]["ci95"] if k in c else None}
        pool.setdefault((c["arch"], k), []).append((a, b))
    out.append(r)
    print(r["arch"], r["domain"], {k: ([round(x, 3) for x in r[k]["ci_paired"]], [round(x, 3) for x in (r[k]["ci_indep"] or [])]) for k in ("small", "large", "large_maskterms")}, flush=True)
P = {}
for (a, k), v in pool.items():
    s, d = np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])
    P[f"{a}|{k}"] = {"sft": float(s.mean()), "rl": float(d.mean()), "ci_paired": ci(d - s)}
    print(a, k, P[f"{a}|{k}"])
if len(sys.argv) > 2:
    sys.exit("subset run: nothing written")
json.dump({"cells": out, "pooled": P}, open(f"{R}/camera_main15_paired.json", "w"), indent=1)
