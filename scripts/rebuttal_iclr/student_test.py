"""Student test: does an explanation help a weaker model answer the question?

Rules fixed before running (2026-11-09):
- Students: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct (used nowhere in training, pair
  construction or judging).
- The student sees the question and options (the "correct answer" line removed), and either no
  explanation or one explanation.
- Primary masking is symmetric: in the explanation, the full text and every key term (>=4
  letters) of EVERY option, and every option letter reference, become [MASK]. So [MASK]
  positions do not point to the correct option; what is left is the reasoning.
- Score: softmax over the option letters at the answer position; we report p(correct) and
  accuracy (argmax). Effects: explanation minus no-explanation, and DPO minus SFT, with a
  paired bootstrap 95% CI over the 500 test items.
- Systems: Gemma 4 SFT / NLI-DPO / judge+NLI (length-matched, SimPO) / judge (length-matched,
  SimPO, seed 42); LLaMA-2 SFT / H_A DPO and Qwen3 SFT / DPO (corrected, SFT-composed evals);
  the student-written reference explanation from the test file.
Output: rl_eval_results/rebuttal_student_test.json
"""
import json, os, re, sys
import numpy as np
import torch
ROOT = "."; os.chdir(ROOT)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

R = "rl_eval_results"
TEST = {"cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "medy1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "medy2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}
G4 = "Gemma4-E4B-DPO"


def sources(d):
    q = "n5" if d in ("cardiff", "sydney") else "ha"
    return {"G4-SFT": (f"{R}/g4shared_sft_{d}_eval.json", "Gemma4-E4B-SFT"),
            "G4-NLI": (f"{R}/g4shared_nli_{d}_eval.json", G4),
            "G4-JudgeNLI-LM": (f"{R}/g4shared_judgenli_lm_{d}_eval.json", G4),
            "G4-Judge-LM": (f"{R}/g4shared_judge_lm_{d}_eval.json", G4),
            "L2-SFT": (f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT"),
            "L2-DPO": (f"{R}/l2fix_ha_{d}_eval.json", "LLaMA2-DPO"),
            "Q3-SFT": (f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT"),
            "Q3-DPO": (f"{R}/q3fix_{q}_{d}_eval.json", "Qwen3-8B-DPO"),
            # added after the first run (LLaMA-2 replication); compared last so the earlier
            # bootstrap draws are unchanged
            "L2-JudgeNLI-LM": (f"{R}/l2fix_l2pool_judgenli_lm_{d}_eval.json", "LLaMA2-DPO"),
            "Q3-JudgeNLI-LM": (f"{R}/q3fix_q3pool_judgenli_lm_{d}_eval.json", "Qwen3-8B-DPO")}


def parse(inp):
    corr = re.search(r"The correct answer is Option ([A-E])", inp).group(1)
    body = re.sub(r"\s*The correct answer is Option [A-E]\.?\s*$", "", inp.strip())
    q = re.search(r"Given question:\s*(.*?)\s*Option A:", body, re.DOTALL).group(1).strip()
    opts = dict(re.findall(r"Option ([A-E]):\s*(.*?)(?=\s*Option [A-E]:|$)", body, re.DOTALL))
    return q, opts, corr


def mask_all(exp, opts):
    out = exp
    for o in sorted(opts.values(), key=len, reverse=True):
        o = o.strip().rstrip(".").strip()
        if o:
            out = re.sub(re.escape(o), "[MASK]", out, flags=re.IGNORECASE)
    terms = {t for o in opts.values() for t in re.findall(r"\b\w{4,}\b", o.lower())}
    for t in sorted(terms, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(t)}\w*", "[MASK]", out, flags=re.IGNORECASE)
    out = re.sub(r"\b[Oo]ption\s*\(?[A-Ea-e]\)?", "[MASK]", out)
    out = re.sub(r"\(([A-E])\)", "[MASK]", out)
    out = re.sub(r"\b[B-E]\b", "[MASK]", out)
    out = re.sub(r"\bA\b(?!\s+[a-z])", "[MASK]", out)  # keep the article "A cell ..."
    return out


def prompt(tok, q, opts, exp):
    s = f"Question: {q}\n" + "".join(f"{k}. {v.strip()}\n" for k, v in sorted(opts.items()))
    if exp is not None:
        s += f"\nAn explanation written by someone else (some words are hidden as [MASK]):\n{exp.strip()[:3000]}\n"
    s += "\nWhich option is correct? Reply with the letter only."
    return tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                   add_generation_prompt=True) + "The answer is "


items, ex = [], {}
for d, tp in TEST.items():
    test = json.load(open(tp))
    src = {k: json.load(open(f))["detailed_results"][n]["generated_explanations"] for k, (f, n) in sources(d).items()}
    for k, v in src.items():
        assert len(v) == len(test), (k, d, len(v))
    for i, it in enumerate(test):
        q, opts, corr = parse(it["input"])
        items.append((d, q, opts, corr))
        ex.setdefault("Human", []).append(it.get("Explanation", "") or "")
        for k, v in src.items():
            ex.setdefault(k, []).append(v[i])
SYSTEMS = ["None"] + list(ex)
masked = {k: [mask_all(e, it[2]) for e, it in zip(v, items)] for k, v in ex.items()}

res = {"rules": __doc__, "n": len(items)}
rng = np.random.default_rng(0)
rng_new = np.random.default_rng(1)  # for comparisons added later, so the first run's draws are unchanged
rng_q3 = np.random.default_rng(2)  # Qwen3 judge+NLI (added last), so neither earlier stream shifts
for sname in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"):
    tok = AutoTokenizer.from_pretrained(sname, padding_side="left")
    m = AutoModelForCausalLM.from_pretrained(sname, dtype=torch.bfloat16).to("cuda:0").eval()
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCDE"}
    P = {}
    for s in SYSTEMS:
        ps = []
        prompts = [prompt(tok, q, o, None if s == "None" else masked[s][i]) for i, (d, q, o, c) in enumerate(items)]
        for b in range(0, len(prompts), 16):
            x = tok(prompts[b:b + 16], return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                lg = m(**x).logits[:, -1, :].float()
            for j, row in enumerate(lg):
                d, q, o, c = items[b + j]
                Ls = sorted(o)
                pr = torch.softmax(row[[letter_ids[L] for L in Ls]], 0).cpu().numpy()
                ps.append((float(pr[Ls.index(c)]), float(Ls[int(pr.argmax())] == c)))
        P[s] = np.array(ps)
        print(f"{sname.split('/')[1]:22s} {s:16s} p(correct) {P[s][:, 0].mean():.3f}  acc {P[s][:, 1].mean():.3f}", flush=True)

    def diff(a, b, k):
        dd = P[a][:, k] - P[b][:, k]
        g = rng_q3 if a == "Q3-JudgeNLI-LM" else rng_new if a == "L2-JudgeNLI-LM" else rng
        bs = [g.choice(dd, len(dd)).mean() for _ in range(5000)]
        return {"diff": float(dd.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    comps = [(s, "None") for s in SYSTEMS[1:] if s not in ("L2-JudgeNLI-LM", "Q3-JudgeNLI-LM")] + [("G4-NLI", "G4-SFT"), ("G4-JudgeNLI-LM", "G4-SFT"),
             ("G4-Judge-LM", "G4-SFT"), ("G4-JudgeNLI-LM", "G4-NLI"), ("L2-DPO", "L2-SFT"), ("Q3-DPO", "Q3-SFT"),
             ("L2-JudgeNLI-LM", "None"), ("L2-JudgeNLI-LM", "L2-SFT"),
             ("Q3-JudgeNLI-LM", "None"), ("Q3-JudgeNLI-LM", "Q3-SFT")]
    out = {"means": {s: {"p": float(P[s][:, 0].mean()), "acc": float(P[s][:, 1].mean())} for s in SYSTEMS},
           "per_item_p": {s: P[s][:, 0].tolist() for s in SYSTEMS},
           "comparisons": {f"{a} - {b}": {"p": diff(a, b, 0), "acc": diff(a, b, 1)} for a, b in comps}}
    for k, v in out["comparisons"].items():
        print(f"  {k:28s} dp {v['p']['diff']:+.3f} [{v['p']['ci'][0]:+.3f},{v['p']['ci'][1]:+.3f}]  "
              f"dacc {v['acc']['diff']:+.3f} [{v['acc']['ci'][0]:+.3f},{v['acc']['ci'][1]:+.3f}]", flush=True)
    res[sname] = out
    del m; torch.cuda.empty_cache()
res["domains"] = [it[0] for it in items]
res["masked_examples"] = {k: v[:3] for k, v in masked.items()}
json.dump(res, open(f"{R}/rebuttal_student_test.json", "w"), indent=1)
