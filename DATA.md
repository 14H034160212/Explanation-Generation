# Data

## What is in the repository

| Path | Content |
|---|---|
| `rl_eval_results/` | Model outputs, per-item scores and judge verdicts behind every table |
| `preference_pools/` | Candidates, scores and preference pairs used for training |

PeerWise questions and student explanations are replaced by placeholders such as
`[PeerWise text 2b0763a814: available on request, see README]`. The code is the first 10 hex digits of the SHA-1 of the
original text (runs of whitespace collapsed to one space, ends trimmed), so it can be matched to the dataset. E-mail
addresses that models had produced are replaced by `[EMAIL]`.

## Requesting the PeerWise data

If you are interested in using the PeerWise dataset referenced in this paper, please email
[Qiming Bao](mailto:bqmbill714@gmail.com) to request a copy. Please note that the data is for your personal use only and
must not be shared with others.

Put the files under `preference_data/` (ignored by git):

| File under `preference_data/` | Items | SHA-256 (first 16) | Used for |
|---|---|---|---|
| `Paul_new_data/Merged_Sydney_Cardiff_Law_Medical_Y1_Y2/generator_merged_avg_3_lenexp_10.json` | 13,211 | `2261212fdc5582b5` | SFT, preference pools |
| `Paul_new_data/Cardiff/Cardiff_vicuna_13b_finetuned_random_100.json` | 100 | `808952d485e27a4d` | test set, Cardiff Biology |
| `Paul_new_data/Sydney/Sydney_vicuna_13b_finetuned_random_100.json` | 100 | `62535dbed92fd506` | test set, Sydney Biology |
| `PeerWiseData/Law/Auckland_law_vicuna_13b_finetuned_random_100.json` | 100 | `acc587a0d1885206` | test set, Auckland Law |
| `PeerWiseData/Medicine/Medicine_year1_vicuna_13b_finetuned_random_100.json` | 100 | `038c5e10d45e525d` | test set, UK Medicine Year 1 |
| `PeerWiseData/Medicine/Medicine_year2_vicuna_13b_finetuned_random_100.json` | 100 | `ff9db7ad7ed11b8a` | test set, UK Medicine Year 2 |
| `Paul_new_data/Cardiff_Sydney_merged_verifier_way_2.json` | 29,484 | `1c3270d6393cdc33` | verifier |
| `Paul_new_data/Cardiff_tierC_generator_{train,test}.json` | 764 / 191 | `55035c7e6350a83c` / `adb219c2663e141b` | Tier-C, Cardiff |
| `Paul_new_data/Sydney_tierC_generator_{train,test}.json` | 307 / 77 | `b9026c646d0321b9` / `4d2ba55482982608` | Tier-C, Sydney |

The Tier-C files are the output of the question-quality filter in the paper's appendix. The filter itself needs the full
PeerWise answer logs and is not included.
