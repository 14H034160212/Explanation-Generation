# RLearner-LLM (ICLR 2027): code and evaluation files

*RLearner-LLM: Entailment-Based Direct Preference Optimization for Educational Explanation Generation.*
Qiming Bao, Juho Leinonen, Paul Denny, Jiamou Liu, Michael J. Witbrock.

The code for the paper is in `scripts/rebuttal_iclr/` and `scripts/python_training/`; model outputs and scores are in
`rl_eval_results/`. Run every script from the repository root. Two Python environments were used: `PY_LLAMA2`
(transformers 4.31) and `PY_GEMMA4` (transformers 5.x, for Qwen3, Gemma 4 and the judges).

Regenerate the paper's tables and Figure 1 (no GPU needed):

```bash
python scripts/rebuttal_iclr/gen_tables.py      # writes paper_draft_arxiv/tables/*.tex
python scripts/rebuttal_iclr/summary_figure.py
```

| Result in the paper | Scripts | Output in `rl_eval_results/` |
|---|---|---|
| Table 2 (main), held-out NLI, masking test | `main15_audit.py`, `main15_paired_ci.py`, `fix_build_evalfiles.py` | `rebuttal_main15_*.json`, `camera_main15_paired.json`, `fixed_*_eval.json` |
| Corrected LLaMA-2 / Qwen3 evaluation | `llama2_eval_composed.py`, `qwen3_eval_composed.py`, `run_fix_evals.sh`, `fix_audit.py` | `l2fix_*`, `q3fix_*`, `rebuttal_fix_audit.json` |
| Table 3 (Gemma 4 shared pool) | `gemma4_pool_*.py`, `run_gemma4_shared*.sh`, `g4shared_audit.py` | `g4shared_*`, `rebuttal_g4shared_*.json` |
| Table 4 (reasoning vs. NLI reward) | `gen_hybrid_tierC_greedy.py`, `judge_hf.py`, `tierC_policy_nli.py` | `p3_full_generations.json`, `rebuttal_reasoning_judge_hf.json` |
| Replication on LLaMA-2 and Qwen3 | `llama2_pool_*.py`, `qwen3_pool_candidates.py`, `run_llama2_replication.sh`, `run_round4.sh`, `run_round5.sh` | `l2fix_l2pool_*`, `q3fix_q3pool_*`, `rebuttal_fix_judge.json` |
| Claude Opus 5.5 judge | `judge_claude_cli.py` | `rebuttal_opus_judge.json` |
| Student test | `student_test.py` | `rebuttal_student_test.json` |
| Reproduced verifier | `train_verifier_repro.py`, `check_verifier_repro.py` | `rebuttal_verifier_repro_check.json` |

**What is not here**
- The PeerWise questions and training files behind these evaluations; they are available on request by e-mail (see
  "PeerWise data" in [README.md](README.md)). Scripts that re-score or re-judge outputs
  need them; the table scripts do not, except for the preference-pair statistics table, which `gen_tables.py` then skips.
  Question text was removed from the `*_generations.json` files added with this release.
- The LoRA adapters, the original Alpaca-7B verifier (lost) and the human raters' individual answer sheets.

**Redaction.** E-mail addresses in model outputs are replaced by `[EMAIL]`, and PeerWise text by placeholders, so
re-scoring the affected outputs can differ slightly from the stored scores. Models trained on PeerWise can still
reproduce short passages of it in their own outputs.
