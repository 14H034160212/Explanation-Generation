"""Check that the released files give the numbers in the paper. No GPU, no PeerWise data, ~10 s.

1. Regenerates the paper's tables (gen_tables.py) and compares them with expected_tables/.
2. Recomputes numbers quoted in the text and in the hand-written appendix tables from the lowest-level
   data released: per-item judge verdicts, per-item student probabilities, per-item scores, model outputs.
Exit code 0 if everything matches. Run from the repository root.
"""
import filecmp, glob, json, os, statistics as st, subprocess, sys
import numpy as np
from scipy.stats import binomtest

R, H = "rl_eval_results", os.path.dirname(os.path.abspath(__file__))
L = lambda f: json.load(open(f"{R}/{f}.json"))
bad = n = 0


def check(what, got, paper, tol):
    global bad, n
    n += 1; ok = abs(got - paper) <= tol + 1e-9; bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {what}: {got:.4g} (paper {paper:g})")


def rate(d):  # from per-item verdicts: 1 = first policy wins, -1 = second wins, 0 = tie or unparsed
    v = d["per_item"]; a, b = v.count(1), v.count(-1)
    return 100 * a / (a + b), binomtest(a, a + b).pvalue, a, b


# ---------------- 1. tables ----------------
subprocess.run([sys.executable, f"{H}/gen_tables.py"], check=True, stdout=subprocess.DEVNULL)
for f in sorted(glob.glob(f"{H}/expected_tables/*.tex")):
    b = os.path.basename(f); g = f"outputs/tables/{b}"
    if not os.path.exists(g):
        print(f"skip {b}: needs the PeerWise files"); continue
    n += 1; same = filecmp.cmp(f, g, shallow=False); bad += not same
    print(("ok  " if same else "DIFF") + f" table {b}")

# ---------------- 2a. main table: scores and lengths from the per-item data ----------------
P = L("camera_main15_paired")["pooled"]
cells = {"LLaMA-2": [f"fixed_llama2_{d}_eval" for d in ("cardiff", "sydney", "law", "medy1", "medy2")],
         "Qwen3": [f"fixed_qwen3_{d}_eval" for d in ("cardiff", "sydney", "law", "medy1", "medy2")],
         "Gemma4": [f"gemma4_{d}_merged_eval" for d in ("cardiff", "sydney", "auckland", "medicine_y1", "medicine_y2")]}
for a, fs in cells.items():
    s, r, ws, wr = [], [], [], []
    for f in fs:
        d = L(f); names = [x["model"] for x in d["results"]]; D = d["detailed_results"]
        for nm, S, W in ((names[0], s, ws), (names[-1], r, wr)):
            S += D[nm]["nli_entailment_scores"]; W += [len(x.split()) for x in D[nm]["generated_explanations"]]
    check(f"{a} pooled training NLI, SFT", np.mean(s), P[f"{a}|small"]["sft"], 2e-3)
    check(f"{a} pooled training NLI, DPO", np.mean(r), P[f"{a}|small"]["rl"], 2e-3)
    check(f"{a} pooled words, DPO", np.mean(wr), P[f"{a}|words"]["rl"], 0.5)
for a, v in (("LLaMA-2", .109), ("Gemma4", .035), ("Qwen3", .007)):
    q = P[f"{a}|large_maskterms"]; check(f"{a} pooled masked gain", q["rl"] - q["sft"], v, 6e-4)

# ---------------- 2b. judges, from per-item verdicts ----------------
Q, M, G = "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-4-31B-it"
fj, gj, oj = L("rebuttal_fix_judge"), L("rebuttal_g4shared_judge"), L("rebuttal_opus_judge")
for d, pair, vals in ((fj, "L2DPO vs L2SFT", (42, 39, 40)), (fj, "Q3DPO vs Q3SFT", (41, 36, 31)), (gj, "NLI vs SFT", (39, 42, 41)),
                      (gj, "JudgeNLILM vs SFT", (46, 52, 50)), (gj, "JudgeNLILM vs NLI", (59, 59, 60)),
                      (fj, "L2JN vs L2SFT", (54, 56, 54)), (fj, "L2JN vs L2NLIS", (56, 56, 58)),
                      (fj, "Q3JN vs Q3SFT", (54, 53, 54)), (fj, "Q3JN vs Q3NLIS", (58, 70, 77))):
    for j, v in zip((Q, M, G), vals):
        if f"{j} | {pair}" in d:
            check(f"{pair}, {j.split('/')[1]}", rate(d[f"{j} | {pair}"])[0], v, 0.51)
        else:
            print(f"skip {pair}, {j}: not in file"); bad += 1
for k, v, p in (("LLaMA-2 L2JN vs L2NLIS", 55.6, .016), ("Gemma4 JudgeNLILM vs NLI", 58.2, .0007), ("Gemma4 JudgeNLILM vs SFT", 47.2, .28),
                ("Gemma4 NLI vs SFT", 41.3, .0003), ("LLaMA-2 L2JN vs L2SFT", 45.7, .071), ("Qwen3 Q3JN vs Q3SFT", 53.4, .22)):
    x = rate(oj[f"claude-opus-5-5 | {k}"]); check(f"Claude Opus 5.5, {k}", x[0], v, .06); check("   its p-value", float(f"{x[1]:.{1 if p < .001 else 2}g}"), p, 1e-9)

# ---------------- 2c. student test, from per-item probabilities ----------------
S = L("rebuttal_student_test")["Qwen/Qwen2.5-3B-Instruct"]
for k, v in (("None", .614), ("Human", .681), ("G4-NLI", .675), ("L2-SFT", .664), ("Q3-JudgeNLI-LM", .683)):
    check(f"student 3B p(correct), {k}", np.mean(S["per_item_p"][k]), v, 6e-4)

# ---------------- 2d. Cardiff reasoning reward (Section 5.3, Table 13) ----------------
p3 = L("p3_judge_full")
for k, v in (("qwen2.5:7b | SimPO vs SFT", 70), ("llama3:8b | SimPO vs SFT", 72), ("deepseek-r1:32b | SimPO vs SFT", 80),
             ("qwen2.5:7b | DPO_v2 vs SFT", 66), ("llama3:8b | DPO_v2 vs SFT", 57), ("qwen2.5:7b | OPD vs SFT", 62), ("llama3:8b | OPD vs SFT", 51)):
    x = p3[k]; check(f"Table 13, {k}", 100 * x["model_win"] / (x["model_win"] + x["SFT_win"]), v, 0.51)
x = L("p3_judge_gpt5mini"); check("gpt-5-mini, SimPO vs SFT", 100 * x["SimPO_win"] / (x["SimPO_win"] + x["SFT_win"]), 82, .51)
x = [100 * v["win"] / (v["win"] + v["sft"]) for v in L("simpo_multiseed_judge").values()]
check("three SimPO seeds, mean", st.mean(x), 76.4, .06); check("three SimPO seeds, s.d. (population)", st.pstdev(x), 0.8, .06)
g = L("p3_full_generations")["generations"]
for k, v in (("SFT", 66), ("SimPO", 68)):
    check(f"words, {k}, 191 questions", np.mean([len(t.split()) for t in g[k]]), v, .6)

# ---------------- 2e. remaining hand-written appendix tables ----------------
for d, v in (("cardiff", .0864), ("sydney", .0837), ("law", .3996), ("med_y1", .1219), ("med_y2", .0668)):
    check(f"Table 7, ILearner-LLM NLI, {d}", L(f"baselines_{d}_k5_eval")["results"][0]["avg_nli_entailment"], v, 6e-5)
for f, a, b in (("llama2_cardiff", .113, .361), ("llama2_sydney", .073, .222), ("qwen3_cardiff", .221, .178), ("qwen3_sydney", .184, .158),
                ("gemma4_cardiff", .186, .390), ("gemma4_sydney", .192, .364)):
    r = L(f"{f}_tierC_eval")["results"]; check(f"Table 12, {f} SFT", r[0]["avg_nli_entailment"], a, 6e-4); check(f"Table 12, {f} DPO", r[-1]["avg_nli_entailment"], b, 6e-4)
for f, k, a in (("gpt_judge_sft_vs_dpov2_cardiff", "Baseline-SFT (K=1)", 69), ("qwen3_hybrid_dpo_vs_sft_gpt_judge_cardiff", "Qwen3-8B-SFT", 5),
                ("gpt_judge_qwen3_hybrid_vs_gpt4omini_cardiff", "Qwen3-8B-DPO", 5)):
    d = L(f); s = "win_a" if d["args"]["model_a_name"] == k else "win_b"; check(f"Table 16, {f}, wins of {k}", d["summary"][s], a, 0)

# ---------------- 2f. preference pools (Table 8, Table 3 pair counts) ----------------
PP = lambda d: json.load(open(f"preference_pools/{d}/preference_pairs.json"))
for d, k, ln, lv, tie, both in (("hybrid_cross_domain_llama2", 239, 7.5, 26.8, 15.5, 50.2), ("n5_qwen3", 143, 1.4, 8.4, 76.9, 14.0),
                                ("hybrid_cross_domain_qwen3", 632, 7.3, 3.5, 63.4, 25.2), ("gemma4_merged", 164, 1.2, 34.1, 36.0, 29.9)):
    x = PP(d); pc = lambda c: 100 * sum(map(c, x)) / len(x)
    check(f"Table 8, {d}: pairs", len(x), k, 0)
    check("   chosen has lower NLI", pc(lambda p: p["chosen_nli"] < p["rejected_nli"]), ln, .06)
    check("   chosen has lower verifier score", pc(lambda p: p["chosen_verifier"] < p["rejected_verifier"]), lv, .06)
    check("   verifier tie", pc(lambda p: p["chosen_verifier"] == p["rejected_verifier"]), tie, .06)
    check("   both higher", pc(lambda p: p["chosen_nli"] > p["rejected_nli"] and p["chosen_verifier"] > p["rejected_verifier"]), both, .06)
for d, k in (("ver", 314), ("ha_w25", 258), ("ha", 257), ("ha_w75", 262), ("nli", 270), ("hm", 159), ("hm_dom", 117), ("masknli", 93), ("nli_n93", 93),
             ("judge", 293), ("judge_nli", 390), ("judge_lm", 182), ("judgenli_lm", 254)):
    check(f"Table 3, pairs, {d}", len(PP(f"gemma4_shared/{d}")), k, 0)
for d, k in (("llama2_shared/nli", 193), ("llama2_shared/judgenli_lm", 203), ("qwen3_shared/nli", 288), ("qwen3_shared/judgenli_lm", 244)):
    check(f"replication pairs, {d}", len(PP(d)), k, 0)
check("Cardiff reasoning pairs", len(PP("gemma4_cardiff_judge")), 321, 0)
check("   length-matched", len(json.load(open("preference_pools/gemma4_cardiff_judge/preference_pairs_lenmatched.json"))), 112, 0)

print(f"\n{n - bad} of {n} checks match" + ("" if not bad else f"; {bad} DIFFER"))
sys.exit(bool(bad))
