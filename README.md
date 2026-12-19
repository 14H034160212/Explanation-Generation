# RLearner-LLM

Code and results for **RLearner-LLM: Entailment-Based Direct Preference Optimization for Educational Explanation
Generation** (ICLR 2027).
Qiming Bao, Juho Leinonen, Paul Denny, Jiamou Liu, Michael J. Witbrock.

RLearner-LLM samples several explanations for a multiple-choice question, scores each with a natural-language-inference
(NLI) model, and trains with DPO on the best versus worst pair. The *answer-masking test* checks whether a gain in
entailment is more than restating the answer.

## Check the paper's numbers (CPU, under a minute)

```bash
pip install -r requirements/tables.txt
bash reproduce.sh
```

This regenerates the tables and Figure 1 from the released outputs into `outputs/tables/`, compares the tables with the
published ones, and recomputes numbers quoted in the text and appendix from per-item verdicts, scores and pairs. It ends
with `136 of 136 checks match`. One table (preference-pair statistics) also needs the PeerWise files; its percentages are
checked separately.

## Where each result comes from

Scripts are in `scripts/iclr2027/` unless another path is given; outputs are in `rl_eval_results/`.

| Result | Scripts | Output |
|---|---|---|
| Models of Table 2 | `run_main_models.sh` | `preference_pools/{hybrid_cross_domain_*,n5_qwen3,gemma4_merged}` |
| Table 2, held-out NLI, masking test | `run_fix_evals.sh`, `fix_build_evalfiles.py`, `main15_audit.py`, `main15_paired_ci.py` | `fixed_*`, `gemma4_*_merged_eval.json`, `rebuttal_main15_*`, `camera_main15_paired.json` |
| Table 3, Gemma 4 shared pool | `run_gemma4_shared*.sh`, `gemma4_pool_*.py`, `g4shared_audit.py` | `g4shared_*`, `rebuttal_g4shared_*` |
| Table 4 and Section 5.3, reasoning reward on Cardiff | `cardiff_reasoning/`, `gen_hybrid_tierC_greedy.py`, `tierC_policy_nli.py` | `p3_*`, `simpo_multiseed_judge.json`, `rebuttal_reasoning_judge_hf.json`, `rebuttal_tierC_policy_nli.json` |
| Replications on LLaMA-2 and Qwen3 | `run_llama2_replication.sh`, `run_round4.sh`, `run_round5.sh`, `fix_audit.py` | `l2fix_*`, `q3fix_*`, `rebuttal_fix_*` |
| Claude Opus 5.5 as judge | `judge_claude_cli.py` | `rebuttal_opus_judge.json` |
| Student test (Section 5.4) | `student_test.py` | `rebuttal_student_test.json` |
| Tier-C runs | `tierC/` | `*_tierC_eval.json` |
| GPT-4o-mini comparisons | `scripts/llm_judge.py` | `gpt_judge_*`, `qwen3_hybrid_dpo_vs_sft_gpt_judge_cardiff.json` |
| Reproduced verifier | `train_verifier_repro.py`, `check_verifier_repro.py` | `rebuttal_verifier_repro_check.json` |

## Re-running the experiments

1. Request the PeerWise data and place it as described in [DATA.md](DATA.md).
2. Create two environments and point `PY_LLAMA2` and `PY_GEMMA4` to their `python`:
   `requirements/llama2.txt` (LLaMA-2) and `requirements/gemma4_qwen3.txt` (Qwen3, Gemma 4, judges).
3. Run from the repository root. Training needs one A100-class GPU per job. The `run_*.sh` files are the ones used for
   the paper; they wait for free memory on GPU 3 or 4 of our machine, so change the GPU numbers for yours.

```bash
bash scripts/iclr2027/run_main_models.sh gemma4     # or llama2, qwen3
bash scripts/iclr2027/run_gemma4_shared_ver.sh      # shared-pool ablation
```

What to expect:

- **Same result every time:** the tables, all judge rates, and the preference pairs of the shared pools, which the pair
  scripts rebuild exactly from the released candidate scores.
- **Close, not identical:** retrained models and newly sampled candidates. LLaMA-2 also samples at test time, so its SFT
  score moves between runs; the paper compares policies only within one run and reports several seeds.
- **Not reproducible exactly:** the preference pools of Table 2, because the original Alpaca-7B verifier is lost. A
  reproduction is provided (Pearson 0.73 with the original's scores) and the original pools are in `preference_pools/`.
- **Not released at this time:** the LoRA adapters and the human raters' individual answer sheets. GPT and Claude judges are
  commercial services and may change.

## PeerWise data

If you are interested in using the PeerWise dataset referenced in this paper, please email
[Qiming Bao](mailto:bqmbill714@gmail.com) to request a copy. Please note that the data is for your personal use only and
must not be shared with others. Question text and student explanations in the released files are replaced by
placeholders; see [DATA.md](DATA.md).

## Earlier work in this repository

`archive/` holds experiments and documents that the ICLR 2027 paper does not use, including the old README files. Their
RLearner-LLM numbers come from an evaluation that applied the DPO adapter without the SFT adapter; please use the paper's
numbers instead. The code for ILearner-LLM (AAAI 2025) is at
[Strong-AI-Lab/Explanation-Generation](https://github.com/Strong-AI-Lab/Explanation-Generation).

## License

The code and released results are free for academic and other non-commercial use under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use is not permitted without a separate licence; please
contact [Qiming Bao](mailto:bqmbill714@gmail.com). Third-party files keep their own licences, listed in
[NOTICE](NOTICE). The PeerWise data is not covered by this license and has its own terms above.

## Citation

```bibtex
@inproceedings{bao2027rlearner,
  title     = {{RLearner-LLM}: Entailment-Based Direct Preference Optimization for Educational Explanation Generation},
  author    = {Bao, Qiming and Leinonen, Juho and Denny, Paul and Liu, Jiamou and Witbrock, Michael J.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
