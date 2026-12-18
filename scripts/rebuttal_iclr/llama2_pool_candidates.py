"""Shared candidate pool for LLaMA-2-13B (pre-specified replication of the Gemma 4 result).

Same 500 prompts as the Gemma 4 shared pool (seed-42 shuffle of the merged SFT corpus).
Generator: LLaMA-2-13B + the Table 1 SFT LoRA (models/rl_sft_llama2_13b_generator).
3 candidates per prompt at the temperatures the original builder used (0.3, 0.5, 0.7;
top-p 0.95, top-k 50, repetition penalty 1.1, 300 new tokens), batched by temperature.
Each candidate is scored once: NLI (deberta-v3-small), answer-masked NLI, ACR, words.
The reasoning judge is added afterwards by gemma4_pool_judge.py (POOL env var).

Output: rl_preference_data_llama2_shared/candidates.json (resumable).
"""
import json, os, random, sys
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/python_training"); sys.path.insert(0, f"{ROOT}/scripts/rebuttal_iclr")
import torch  # noqa: E402
import rl_build_preference_data_nli as B  # noqa: E402
from gemma4_pool_candidates import mask_terms, DATA  # noqa: E402

BASE = "meta-llama/Llama-2-13b-hf"
SFT = "./models/rl_sft_llama2_13b_generator"
OUT = "rl_preference_data_llama2_shared/candidates.json"
TEMPS, BS = (0.3, 0.5, 0.7), 8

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
gm, gt = B.load_llama2_generator(BASE, SFT, "cuda:0")
gt.padding_side = "left"


@torch.no_grad()
def gen(prompts, temp):
    x = gt(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda:0")
    o = gm.generate(**x, max_new_tokens=300, do_sample=True, temperature=temp, top_p=0.95, top_k=50,
                    repetition_penalty=1.1, pad_token_id=gt.eos_token_id)
    return [gt.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in o]


for b in range(0, len(todo), BS):
    batch = todo[b:b + BS]
    prompts = [B.make_llama2_dpo_prompt(gt, i, p) for _, i, p, _ in batch]
    outs = [gen(prompts, t) for t in TEMPS]
    for k, (qid, instr, inp, opt) in enumerate(batch):
        exps = [outs[t][k] for t in range(len(TEMPS))]
        nli = B.score_by_nli(nli_m, nli_t, exps, opt, ent, "cpu")
        mnli = B.score_by_nli(nli_m, nli_t, [mask_terms(e, opt) for e in exps], opt, ent, "cpu")
        done.append({"qid": qid, "instruction": instr, "question_input": inp, "correct_option_text": opt,
                     "prompt": prompts[k],
                     "cands": [{"text": e, "nli": n, "masked_nli": m, "acr": B.answer_coverage_rate(e, opt),
                                "words": len(e.split())} for e, n, m in zip(exps, nli, mnli)]})
    json.dump(done, open(OUT, "w"), ensure_ascii=False)
    print(f"gen {len(done)}/{len(qs)}", flush=True)
print("gen done", len(done), flush=True)
