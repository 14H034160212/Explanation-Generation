"""Preference pairs for the LLaMA-2 shared pool (pre-specified, same rules as Gemma 4).
  nli          : best vs worst NLI, gap >= 0.05                       (the Gemma 4 NLI rule)
  judgenli_lm  : 0.5*judge_wins/4 + 0.5*NLI over candidate pairs within 15 words of each
                 other, largest gap, gap >= 0.05                       (the Gemma 4 round-3 rule)
Fallback fixed in advance: LLaMA-2 outputs are long, so if fewer than 100 judgenli_lm pairs
pass the 15-word rule, the length window becomes 15% of the pair's mean length."""
import json, os, itertools
ROOT = "."; os.chdir(ROOT)
P = os.environ.get("POOLDIR", "rl_preference_data_llama2_shared")
C = json.load(open(f"{P}/candidates.json"))
K = ("nli", "masked_nli", "acr", "words", "judge_wins")
nli = lambda c: c["nli"]
jn = lambda c: 0.5 * c["judge_wins"] / 4 + 0.5 * c["nli"]


def row(q, a, b, f):
    return {"prompt": q["prompt"], "chosen": a["text"], "rejected": b["text"], "gap": f(a) - f(b),
            "question_input": q["question_input"], "correct_option_text": q["correct_option_text"],
            **{f"chosen_{k}": a.get(k) for k in K}, **{f"rejected_{k}": b.get(k) for k in K}}


def best_worst(f, gap):
    out = []
    for q in C:
        cs = [c for c in q["cands"] if c["text"].strip()]
        if len(cs) < 2:
            continue
        a, b = max(cs, key=f), min(cs, key=f)
        if f(a) - f(b) >= gap:
            out.append(row(q, a, b, f))
    return out


def matched(f, gap, near):
    out = []
    for q in C:
        cs = [c for c in q["cands"] if c["text"].strip()]
        el = [(a, b) if f(a) >= f(b) else (b, a) for a, b in itertools.combinations(cs, 2) if near(a, b)]
        if el:
            a, b = max(el, key=lambda p: f(p[0]) - f(p[1]))
            if f(a) - f(b) >= gap:
                out.append(row(q, a, b, f))
    return out


V = {"nli": best_worst(nli, 0.05)}
V["judgenli_lm"] = matched(jn, 0.05, lambda a, b: abs(a["words"] - b["words"]) <= 15)
rule = "15 words"
if len(V["judgenli_lm"]) < 100:
    V["judgenli_lm"] = matched(jn, 0.05, lambda a, b: abs(a["words"] - b["words"]) <= 0.15 * (a["words"] + b["words"]) / 2)
    rule = "15% of mean length (fallback)"
stats = {"judgenli_lm_rule": rule}
for name, pairs in V.items():
    os.makedirs(f"{P}/{name}", exist_ok=True)
    json.dump(pairs, open(f"{P}/{name}/preference_pairs.json", "w"), ensure_ascii=False, indent=1)
    n = len(pairs) or 1
    stats[name] = {"pairs": len(pairs), **{f"{s}_{k}": sum(p[f"{s}_{k}"] for p in pairs) / n
                                           for s in ("chosen", "rejected") for k in ("nli", "masked_nli", "words", "judge_wins")}}
    print(name, {k: round(v, 3) for k, v in stats[name].items()})
print("judgenli_lm length rule:", rule)
json.dump(stats, open(f"{P}/pair_stats.json", "w"), indent=1)
