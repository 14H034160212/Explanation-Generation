"""Shared candidate pool for Qwen3-8B (pre-specified replication of the Gemma 4 / LLaMA-2
judge+NLI result, fixed 2026-11-10 before running).

Same 500 prompts as the Gemma 4 and LLaMA-2 shared pools (seed-42 shuffle of the merged SFT corpus).
Generator: Qwen3-8B + the Table 1 SFT LoRA (models/rl_sft_qwen3_8b_generator), merged.
3 candidates per prompt with the settings of the original Qwen3 preference builder
(rl_build_preference_data_qwen3.py): chat template, thinking off, T=0.7, top-p 0.9, 300 new tokens.
Each candidate is scored once: NLI (deberta-v3-small), answer-masked NLI, ACR, words.
The reasoning judge is added afterwards by gemma4_pool_judge.py (POOL env var).

Output: rl_preference_data_qwen3_shared/candidates.json (resumable).
"""
import json, os, random, sys
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/python_training"); sys.path.insert(0, f"{ROOT}/scripts/rebuttal_iclr")
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402
import rl_build_preference_data_nli as B  # noqa: E402
from gemma4_pool_candidates import mask_terms, DATA  # noqa: E402

BASE = "Qwen/Qwen3-8B"
SFT = "./models/rl_sft_qwen3_8b_generator"
OUT = "rl_preference_data_qwen3_shared/candidates.json"
N, BS = 3, 16

raw = json.load(open(DATA, encoding="utf-8"))
random.seed(42); random.shuffle(raw)
qs = []
for qid, item in enumerate(raw[:500]):
    instr, inp = item.get("instruction", "").strip(), item.get("input", "").strip()
    _, opt = B.extract_correct_option_text(inp)
    if inp and opt:
        qs.append((qid, instr, inp, opt))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
done = json.load(open(OUT)) if os.path.exists(OUT) else []
have = {d["qid"] for d in done}
todo = [q for q in qs if q[0] not in have]
torch.manual_seed(42)
nli_m, nli_t, ent = B.load_nli_model("cross-encoder/nli-deberta-v3-small", "cpu", "cache")
tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
tok.pad_token = tok.pad_token or tok.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, SFT).merge_and_unload().to("cuda:0").eval()


def prompt(instr, inp):
    return tok.apply_chat_template([{"role": "user", "content": f"{instr}\n\n{inp}"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def gen(prompts):
    x = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
    o = m.generate(**x, max_new_tokens=300, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
    return [tok.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in o]


for b in range(0, len(todo), BS):
    batch = todo[b:b + BS]
    prompts = [prompt(i, p) for _, i, p, _ in batch]
    outs = [gen(prompts) for _ in range(N)]
    for k, (qid, instr, inp, opt) in enumerate(batch):
        exps = [outs[t][k] for t in range(N)]
        nli = B.score_by_nli(nli_m, nli_t, exps, opt, ent, "cpu")
        mnli = B.score_by_nli(nli_m, nli_t, [mask_terms(e, opt) for e in exps], opt, ent, "cpu")
        done.append({"qid": qid, "instruction": instr, "question_input": inp, "correct_option_text": opt,
                     "prompt": prompts[k],
                     "cands": [{"text": e, "nli": n, "masked_nli": mm, "acr": B.answer_coverage_rate(e, opt),
                                "words": len(e.split())} for e, n, mm in zip(exps, nli, mnli)]})
    json.dump(done, open(OUT, "w"), ensure_ascii=False)
    print(f"gen {len(done)}/{len(qs)}", flush=True)
print("gen done", len(done), flush=True)
