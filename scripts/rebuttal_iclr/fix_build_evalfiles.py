"""Turn the corrected (SFT-composed) LLaMA-2 / Qwen3 evaluations into eval files with the
original rl_evaluation.py layout ("results" summary rows + "detailed_results"), so that
main15_audit.py --spec and gen_tables.py treat them exactly like the submitted cells.

Per row: BLEU and BERTScore vs the student explanation (nltk / bert_score lang=en, as in
rl_evaluation.py), answer-anchored BERTScore, ACR, NLI entailment (DeBERTa-v3-small, hypothesis
= correct option text, as the audit uses). The verifier score is not recomputed (the original
verifier is lost; Appendix "Reproducing the Verifier"), so avg_verifier_score is None.
Writes rl_eval_results/fixed_<arch>_<dom>_eval.json and rl_eval_results/fixed_main_spec.json.
"""
import json, os, sys
import numpy as np
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/rebuttal_iclr"); sys.path.insert(0, f"{ROOT}/scripts/python_training")
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu  # noqa: E402
from bert_score import score as bert_score_fn  # noqa: E402
from main15_audit import Scorer  # noqa: E402
from eval_alignment import correct_option_text  # noqa: E402

R = "rl_eval_results"
TEST = {"Cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "Sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "Law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "MedY1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "MedY2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}
LOW = {"Cardiff": "cardiff", "Sydney": "sydney", "Law": "law", "MedY1": "medy1", "MedY2": "medy2"}
small = Scorer("cross-encoder/nli-deberta-v3-small", "cuda:0")
sm = SmoothingFunction().method1


def rows(arch, dom):
    d = LOW[dom]
    if arch == "LLaMA-2":
        return [("LLaMA2-SFT", f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT"),
                ("LLaMA2-DPO (H_A)", f"{R}/l2fix_ha_{d}_eval.json", "LLaMA2-DPO")]
    q = "n5" if d in ("cardiff", "sydney") else "ha"
    return [("Qwen3-8B-SFT", f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT"),
            ("Qwen3-8B-DPO", f"{R}/q3fix_{q}_{d}_eval.json", "Qwen3-8B-DPO")]


spec = []
for arch in ("LLaMA-2", "Qwen3"):
    for dom, tp in TEST.items():
        items = json.load(open(tp))
        refs = [(it.get("Explanation") or "").strip() for it in items]
        opts = [correct_option_text(it["input"]) for it in items]
        out = {"test_data_path": tp, "note": "corrected re-evaluation: DPO LoRA applied on base+SFT (merged)",
               "results": [], "detailed_results": {}}
        for name, f, key in rows(arch, dom):
            r = json.load(open(f))["detailed_results"][key]
            g = [x if x.strip() else "." for x in r["generated_explanations"]]
            bleu = [sentence_bleu([ref.split()], x.split(), smoothing_function=sm) for ref, x in zip(refs, g)]
            _, _, F = bert_score_fn(g, [ref or "." for ref in refs], lang="en", verbose=False)
            _, _, Fa = bert_score_fn(g, [o or "." for o in opts], lang="en", verbose=False)
            nli = small(g, opts)
            out["detailed_results"][name] = {"generated_explanations": r["generated_explanations"], "acr_scores": r["acr_scores"],
                                             "bleu_scores": bleu, "bert_scores": F.tolist(), "bert_scores_answer": Fa.tolist(),
                                             "nli_entailment_scores": nli.tolist(), "source_file": f}
            out["results"].append({"model": name, "avg_bleu": float(np.mean(bleu)), "avg_bert_score_f1": float(F.mean()),
                                   "avg_bert_score_f1_answer_anchored": float(Fa.mean()),
                                   "avg_answer_coverage_rate": float(np.mean(r["acr_scores"])),
                                   "avg_nli_entailment": float(nli.mean()), "avg_verifier_score": None, "n": len(g)})
            print(arch, dom, name, {k: round(v, 4) for k, v in out["results"][-1].items() if isinstance(v, float)}, flush=True)
        fn = f"{R}/fixed_{arch.lower().replace('-', '')}_{LOW[dom]}_eval.json"
        json.dump(out, open(fn, "w"), ensure_ascii=False, indent=1)
        spec.append(["fixed", arch, dom, fn, out["results"][0]["model"], out["results"][1]["model"]])
json.dump(spec, open(f"{R}/fixed_main_spec.json", "w"), indent=1)
print("wrote spec", len(spec))
