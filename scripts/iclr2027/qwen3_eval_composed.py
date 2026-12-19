"""Re-evaluate Qwen3-8B with adapters composed the way they were trained.

rl_evaluate_qwen3.py loaded only one LoRA on the bare base, but rl_train_dpo_qwen3.py trains the
DPO LoRA on base+SFT (merged). Here: base -> merge SFT LoRA -> (optionally) DPO LoRA. Prompt and
decoding are unchanged from rl_evaluate_qwen3.py: chat template, thinking off, greedy, 300 tokens.

Usage: qwen3_eval_composed.py TAG [--dpo PATH] [--doms cardiff,sydney]
Writes rl_eval_results/q3fix_<TAG>_<dom>_eval.json.
"""
import argparse, json, os, sys
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/python_training")
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402
import rl_build_preference_data_nli as B  # noqa: E402

TEST = {"cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "medy1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "medy2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}


def acr_of(gens, items):
    return [B.answer_coverage_rate(g, B.extract_correct_option_text(it["input"])[1] or "") for g, it in zip(gens, items)]

BASE = "Qwen/Qwen3-8B"
SFT = "./models/rl_sft_qwen3_8b_generator"
ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--dpo"); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--doms", default=",".join(TEST))
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
tok.pad_token = tok.pad_token or tok.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, SFT).merge_and_unload()
if a.dpo:
    m = PeftModel.from_pretrained(m, a.dpo).merge_and_unload()
m = m.to("cuda:0").eval()
name = "Qwen3-8B-DPO" if a.dpo else "Qwen3-8B-SFT"

for dom in a.doms.split(","):
    out = f"rl_eval_results/q3fix_{a.tag}_{dom}_eval.json"
    if os.path.exists(out):
        continue
    items = json.load(open(TEST[dom]))
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"{it['instruction'].strip()}\n\n{it['input'].strip()}"}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in items]
    gens = []
    for b in range(0, len(prompts), a.bs):
        x = tok(prompts[b:b + a.bs], return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
        gens += [tok.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in o]
        print(f"{a.tag} {dom} {len(gens)}/{len(items)}", flush=True)
    json.dump({"test_data_path": TEST[dom], "config": vars(a),
               "detailed_results": {name: {"generated_explanations": gens, "acr_scores": acr_of(gens, items)}}},
              open(out, "w"), ensure_ascii=False, indent=1)
    print("wrote", out, flush=True)
