"""Table-2 metrics for the corrected (adapter-composed) LLaMA-2 and Qwen3 evaluations.

Per test set: SFT vs DPO on NLI (training scorer), held-out NLI, masked held-out NLI, words,
copies, with a paired bootstrap CI of each change (same items, same order; Qwen3 decodes
greedily, LLaMA-2 samples with a fixed seed per batch). Next to it, the same numbers from the
submitted pipeline's eval files, for comparison.
Output: rl_eval_results/rebuttal_fix_audit.json
"""
import json, os, sys
import numpy as np
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/rebuttal_iclr"); sys.path.insert(0, f"{ROOT}/scripts/python_training")
from main15_audit import Scorer, mask_terms, contains  # noqa: E402
from eval_alignment import correct_option_text  # noqa: E402

R = "rl_eval_results"
TEST = {"cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "medy1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "medy2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}
# (model, domain) -> (sft file, sft name, dpo file, dpo name)
RUNS = {}
for d in TEST:
    RUNS[("LLaMA-2", d)] = (f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT", f"{R}/l2fix_ha_{d}_eval.json", "LLaMA2-DPO")
    q = "n5" if d in ("cardiff", "sydney") else "ha"
    RUNS[("Qwen3", d)] = (f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT", f"{R}/q3fix_{q}_{d}_eval.json", "Qwen3-8B-DPO")
    # LLaMA-2 shared-pool replication (SimPO) and extra sampling seeds; skipped until they exist
    for tag in ("l2pool_judgenli_lm", "l2pool_nli"):
        RUNS[(f"L2:{tag}", d)] = (f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT", f"{R}/l2fix_{tag}_{d}_eval.json", "LLaMA2-DPO")
    for tag in ("q3pool_judgenli_lm", "q3pool_nli"):
        RUNS[(f"Q3:{tag}", d)] = (f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT", f"{R}/q3fix_{tag}_{d}_eval.json", "Qwen3-8B-DPO")
    for tag in ("l2pool_judgenli_lm", "l2pool_nli"):
        for sd in (2, 3):
            RUNS[(f"L2:{tag}_s{sd}", d)] = (f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT", f"{R}/l2fix_{tag}_s{sd}_{d}_eval.json", "LLaMA2-DPO")
    for tag in ("q3pool_judgenli_lm", "q3pool_nli"):  # Qwen3 SimPO training seeds (round 5)
        for sd in (2, 3):
            RUNS[(f"Q3:{tag}_s{sd}", d)] = (f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT", f"{R}/q3fix_{tag}_s{sd}_{d}_eval.json", "Qwen3-8B-DPO")
    for sd in (2, 3):
        RUNS[(f"L2:seed{sd}", d)] = (f"{R}/l2fix_sft_s{sd}_{d}_eval.json", "LLaMA2-SFT", f"{R}/l2fix_ha_s{sd}_{d}_eval.json", "LLaMA2-DPO")
small = Scorer("cross-encoder/nli-deberta-v3-small", "cuda:0")
large = Scorer("cross-encoder/nli-deberta-v3-large", "cuda:0")
rng = np.random.default_rng(0)
# Runs added on 2026-11-10 draw from their own generator, so the earlier runs' intervals are unchanged.
rng_new = np.random.default_rng(1)
# Round-5 runs (Qwen3 training seeds) get a third generator, so neither earlier stream shifts.
rng_r5 = np.random.default_rng(2)
R5 = lambda model: model.startswith("Q3:q3pool") and model[-3:] in ("_s2", "_s3")
NEW = lambda model: model.startswith("Q3:") or (model.startswith("L2:l2pool") and model[-3:] in ("_s2", "_s3"))


def metrics(exps, hyp):
    exps = [e if e.strip() else "." for e in exps]
    return {"nli": small(exps, hyp), "large": large(exps, hyp),
            "masked": large([mask_terms(e, o) for e, o in zip(exps, hyp)], hyp),
            "words": np.array([len(e.split()) for e in exps], float),
            "copies": np.array([contains(e, o) for e, o in zip(exps, hyp)], float)}


out, pooled = {}, {}
for (model, d), (fs, ns, fd, nd) in RUNS.items():
    if not (os.path.exists(fs) and os.path.exists(fd)):
        continue
    hyp = [correct_option_text(it["input"]) for it in json.load(open(TEST[d]))]
    S = metrics(json.load(open(fs))["detailed_results"][ns]["generated_explanations"], hyp)
    D = metrics(json.load(open(fd))["detailed_results"][nd]["generated_explanations"], hyp)
    row = {}
    for k in S:
        diff = D[k] - S[k]
        g = rng_r5 if R5(model) else rng_new if NEW(model) else rng
        bs = [g.choice(diff, len(diff)).mean() for _ in range(5000)]
        row[k] = {"sft": float(S[k].mean()), "dpo": float(D[k].mean()),
                  "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out[f"{model}|{d}"] = row
    pooled.setdefault(model, []).append((S, D))
    print(f"{model:24s} {d:8s} " + "  ".join(
        f"{k} {row[k]['sft']:.3f}->{row[k]['dpo']:.3f} [{row[k]['ci'][0]:+.3f},{row[k]['ci'][1]:+.3f}]" if k not in ("words",)
        else f"words {row[k]['sft']:.0f}->{row[k]['dpo']:.0f}" for k in S), flush=True)
for model, sd in pooled.items():  # all test sets together (500 items when complete)
    row = {}
    for k in sd[0][0]:
        S = np.concatenate([a[k] for a, _ in sd]); D = np.concatenate([b[k] for _, b in sd]); diff = D - S
        g = rng_r5 if R5(model) else rng_new if NEW(model) else rng
        bs = [g.choice(diff, len(diff)).mean() for _ in range(5000)]
        row[k] = {"sft": float(S.mean()), "dpo": float(D.mean()), "n": len(diff),
                  "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out[f"{model}|ALL"] = row
    print(f"{model:24s} ALL(n={len(diff)}) " + "  ".join(f"{k} {row[k]['sft']:.3f}->{row[k]['dpo']:.3f} [{row[k]['ci'][0]:+.3f},{row[k]['ci'][1]:+.3f}]" for k in row), flush=True)
json.dump(out, open(f"{R}/rebuttal_fix_audit.json", "w"), indent=1)
