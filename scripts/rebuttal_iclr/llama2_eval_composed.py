"""Re-evaluate LLaMA-2-13B with the adapters composed the way they were trained.

rl_evaluation.py applied the DPO LoRA to the bare base model, but rl_train_dpo.py trains that
LoRA on base+SFT (merged). It also prompted with "Instruction: ... Output:", while SFT and DPO
were trained on the Alpaca template. Here: base -> merge SFT LoRA -> (optionally) apply the
DPO LoRA, Alpaca prompt, same sampling as rl_evaluation (T=0.5, top-k 50, rep. penalty 1.1,
512 new tokens), a fixed seed per item, every row kept (empty outputs stay as "").

Usage: llama2_eval_composed.py TAG [--dpo PATH] [--prompt alpaca|legacy] [--seed0 1000]
Writes rl_eval_results/l2fix_<TAG>_<dom>_eval.json in the {"detailed_results": {NAME: ...}} layout.
"""
import argparse, json, os, sys
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/python_training")
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402
import rl_build_preference_data_nli as B  # noqa: E402

BASE = "meta-llama/Llama-2-13b-hf"
SFT = "./models/rl_sft_llama2_13b_generator"
TEST = {"cardiff": "preference_data/Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json",
        "sydney": "preference_data/Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json",
        "law": "preference_data/PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json",
        "medy1": "preference_data/PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json",
        "medy2": "preference_data/PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json"}
GEN_INSTR = ("As an explanation generation expert, can you generate the explanation for the given input?")

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--dpo"); ap.add_argument("--prompt", default="alpaca")
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--seed0", type=int, default=1000); ap.add_argument("--doms", default=",".join(TEST))
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(BASE, use_fast=False, padding_side="left")
tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, SFT).merge_and_unload()
if a.dpo:
    m = PeftModel.from_pretrained(m, a.dpo).merge_and_unload()
m = m.to("cuda:0").eval()
name = "LLaMA2-DPO" if a.dpo else "LLaMA2-SFT"


def prompt(it):
    instr = (it.get("instruction") or GEN_INSTR).replace("</s>", "").strip()
    inp = it.get("input", "").replace("</s>", "").strip()
    if a.prompt == "alpaca":
        return B.ALPACA_PROMPT_TEMPLATE.format(instruction=instr, input=inp)
    return f"Instruction: {instr}\n\nInput: {inp}\n\nOutput: "


for dom in a.doms.split(","):
    out = f"rl_eval_results/l2fix_{a.tag}_{dom}_eval.json"
    if os.path.exists(out):
        continue
    items = json.load(open(TEST[dom]))
    gens = []
    for b in range(0, len(items), a.bs):
        chunk = items[b:b + a.bs]
        torch.manual_seed(a.seed0 + b)  # same seed for the same batch in every run
        x = tok([prompt(it) for it in chunk], return_tensors="pt", padding=True, truncation=True,
                max_length=1024).to("cuda:0")
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=512, do_sample=True, temperature=0.5, top_k=50, top_p=1.0,
                           repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
        gens += [tok.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in o]
        print(f"{a.tag} {dom} {len(gens)}/{len(items)}", flush=True)
    acr = [B.answer_coverage_rate(g, B.extract_correct_option_text(it["input"])[1] or "") for g, it in zip(gens, items)]
    json.dump({"test_data_path": TEST[dom], "config": vars(a),
               "detailed_results": {name: {"generated_explanations": gens, "acr_scores": acr}}},
              open(out, "w"), ensure_ascii=False, indent=1)
    print("wrote", out, flush=True)
