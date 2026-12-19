"""Pool the corrected (adapter-composed) LLaMA-2 / Qwen3 eval generations into judge_hf.py's
{"test_inputs", "generations"} format. Every row is kept in test-file order, so judging by
position is exact. Qwen3 DPO = N=5 H_M on Cardiff/Sydney, H_A elsewhere (as in Table 1)."""
import json, os
ROOT = "."; os.chdir(ROOT)
R = "rl_eval_results"
TEST = {"cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "medy1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "medy2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}
inputs, doms = [], []
EXTRA = {"Q3JN": ("q3fix_q3pool_judgenli_lm", "Qwen3-8B-DPO"), "Q3NLIS": ("q3fix_q3pool_nli", "Qwen3-8B-DPO"),
         **{f"L2{v}_s{sd}": (f"l2fix_l2pool_{t}_s{sd}", "LLaMA2-DPO") for v, t in (("JN", "judgenli_lm"), ("NLIS", "nli")) for sd in (2, 3)},
         **{f"Q3{v}_s{sd}": (f"q3fix_q3pool_{t}_s{sd}", "Qwen3-8B-DPO") for v, t in (("JN", "judgenli_lm"), ("NLIS", "nli")) for sd in (2, 3)}}
gens = {k: [] for k in ["L2SFT", "L2DPO", "Q3SFT", "Q3DPO", "L2JN", "L2NLIS", *EXTRA]}
for d, tp in TEST.items():
    items = json.load(open(tp))
    q = "n5" if d in ("cardiff", "sydney") else "ha"
    src = {"L2SFT": (f"{R}/l2fix_sft_{d}_eval.json", "LLaMA2-SFT"), "L2DPO": (f"{R}/l2fix_ha_{d}_eval.json", "LLaMA2-DPO"),
           "Q3SFT": (f"{R}/q3fix_sft_{d}_eval.json", "Qwen3-8B-SFT"), "Q3DPO": (f"{R}/q3fix_{q}_{d}_eval.json", "Qwen3-8B-DPO"),
           # LLaMA-2 shared-pool replication (SimPO): judge+NLI length-matched, and the NLI control
           "L2JN": (f"{R}/l2fix_l2pool_judgenli_lm_{d}_eval.json", "LLaMA2-DPO"),
           "L2NLIS": (f"{R}/l2fix_l2pool_nli_{d}_eval.json", "LLaMA2-DPO"),
           # Qwen3 shared-pool replication and LLaMA-2 extra SimPO training seeds (added 2026-11-10)
           **{k: (f"{R}/{t}_{d}_eval.json", n) for k, (t, n) in EXTRA.items()}}
    for k, (f, n) in src.items():
        if not os.path.exists(f):
            gens[k] += [None] * len(items); continue
        g = json.load(open(f))["detailed_results"][n]["generated_explanations"]
        assert len(g) == len(items), (f, len(g))
        gens[k] += [x if x.strip() else "." for x in g]
    inputs += [it["input"].strip() for it in items]; doms += [d] * len(items)
gens = {k: v for k, v in gens.items() if None not in v}
json.dump({"test_inputs": inputs, "domains": doms, "generations": gens},
          open(f"{R}/fix_judge_generations.json", "w"), ensure_ascii=False)
for k, v in gens.items():
    print(k, len(v), "mean words", round(sum(len(x.split()) for x in v) / len(v), 1))
