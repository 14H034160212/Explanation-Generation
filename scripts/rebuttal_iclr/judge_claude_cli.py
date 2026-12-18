"""External strong judge: Claude Opus 5.5 through the Claude Code CLI (print mode, no tools).

Same system prompt, same user message, same per-item order flip (odd items swapped) and same
{"better":1|2|0} protocol as judge_hf.py, one call per item. Pairs (fixed 2026-11-10):
  LLaMA-2  L2JN vs L2NLIS            (rl_eval_results/fix_judge_generations.json)
  Gemma 4  JudgeNLILM vs NLI         (rl_eval_results/g4shared_judge_generations.json)
  Added 2026-11-11: Gemma 4 JudgeNLILM vs SFT, Gemma 4 NLI vs SFT, LLaMA-2 L2JN vs L2SFT, Qwen3 Q3JN vs Q3SFT
Raw replies are cached per item (resumable). Output merged into rl_eval_results/rebuttal_opus_judge.json
under the same keys/fields as judge_hf.py.
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = "."; os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/scripts/rebuttal_iclr")
from judge_hf import SYS, parse, lastj  # noqa: E402

CLI = os.path.expanduser("~/.npm/_npx/0871aad21b549bc6/node_modules/.bin/claude")  # Claude Code 2.1.322
MODEL = "claude-opus-5-5"
R = "rl_eval_results"
JOBS = [("LLaMA-2", f"{R}/fix_judge_generations.json", "L2JN", "L2NLIS"),
        ("Gemma4", f"{R}/g4shared_judge_generations.json", "JudgeNLILM", "NLI"),
        # added 2026-11-11 (fixed before running): each policy against SFT, seed 42
        ("Gemma4", f"{R}/g4shared_judge_generations.json", "JudgeNLILM", "SFT"),
        ("Gemma4", f"{R}/g4shared_judge_generations.json", "NLI", "SFT"),
        ("LLaMA-2", f"{R}/fix_judge_generations.json", "L2JN", "L2SFT"),
        ("Qwen3", f"{R}/fix_judge_generations.json", "Q3JN", "Q3SFT")]
CACHE = f"{R}/opus_judge_cache.jsonl"
OUT = f"{R}/rebuttal_opus_judge.json"
WORKERS = int(os.environ.get("WORKERS", "6"))
LIMIT = int(os.environ.get("LIMIT", "0"))  # >0: smoke test, nothing written to OUT

cache = {}
if os.path.exists(CACHE):
    for line in open(CACHE):
        r = json.loads(line); cache[r["key"]] = r


def call(user):
    for _ in range(4):
        p = subprocess.run([CLI, "-p", "--model", MODEL, "--tools", "", "--system-prompt", SYS,
                            "--no-session-persistence", "--setting-sources", "", "--output-format", "json"],
                           input=user, capture_output=True, text=True, timeout=600, cwd="/tmp")
        try:
            d = json.loads(p.stdout)
            if d.get("terminal_reason") == "completed":
                return d.get("result", ""), d.get("total_cost_usd", 0.0), list(d.get("modelUsage", {}))
        except Exception:
            pass
    return None, 0.0, []


def item(job, i, q, ans, e1, e2, swap):
    key = f"{job}|{i}"
    if key in cache:
        return cache[key]
    user = f"Question:\n{q}\nCorrect answer: {ans}\n\nExplanation 1:\n{e1}\n\nExplanation 2:\n{e2}\n"
    txt, cost, models = call(user)
    r = {"key": key, "swap": swap, "reply": txt, "cost": cost, "models": models}
    with open(CACHE, "a") as f:
        f.write(json.dumps(r) + "\n")
    cache[key] = r
    return r


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name, gf, A, B in JOBS:
    d = json.load(open(gf)); inputs, g = d["test_inputs"], d["generations"]
    job = f"{name}:{A}:{B}"
    tasks = []
    for i in range(LIMIT or len(inputs)):
        q, ans = parse(inputs[i]); swap = (i % 2 == 1)
        e1, e2 = (g[B][i], g[A][i]) if swap else (g[A][i], g[B][i])
        tasks.append((job, i, q, ans, e1, e2, swap))
    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(lambda t: item(*t), tasks))
    win = lose = tie = bad = 0; per = []; cost = 0.0
    for r in rows:
        cost += r["cost"] or 0.0
        o = lastj(r["reply"])
        try:
            v = int(o["better"])
        except Exception:
            bad += 1; per.append(None); continue
        if v == 0:
            tie += 1; per.append(0)
        elif (v == 1 and not r["swap"]) or (v == 2 and r["swap"]):
            win += 1; per.append(1)
        else:
            lose += 1; per.append(-1)
    nt = win + lose
    key = f"{MODEL} | {name} {A} vs {B}"
    res[key] = {"n": win + lose + tie, "A_win": win, "B_win": lose, "tie": tie, "unparsed": bad,
                "A_nontie_rate": win / max(nt, 1), "per_item": per, "cost_usd": cost}
    print(f"{key}: {A} {win} / {B} {lose} / tie {tie} (unparsed {bad}) -> {A} non-tie {win/max(nt,1):.1%}  cost ${cost:.2f}", flush=True)
    if not LIMIT:
        json.dump(res, open(OUT, "w"), indent=1)
