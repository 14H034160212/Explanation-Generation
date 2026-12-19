"""Summary figure: what each check says, per base model and reward.

Rows: LLaMA-2 NLI-DPO (H_A), Qwen3 NLI-DPO, Gemma 4 NLI-DPO (shared pool), LLaMA-2 judge+NLI
(SimPO, length-matched), Qwen3 judge+NLI, Gemma 4 judge+NLI (SimPO, length-matched).
(a) masked held-out NLI change vs. SFT, pooled over 500 test items, 95% bootstrap CI;
(b) three LLM judges, % of non-tied pairs won against SFT;
(c) student test (Qwen2.5-3B), change in p(correct) vs. SFT in points, 95% CI.
Every number is read from the evaluation JSON files. Output: outputs/tables/fig_summary.pdf
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "."; os.chdir(ROOT); os.makedirs("outputs/tables", exist_ok=True)
R = "rl_eval_results"
fa = json.load(open(f"{R}/rebuttal_fix_audit.json"))
ga = json.load(open(f"{R}/rebuttal_g4shared_audit.json"))["variants"]
fj = json.load(open(f"{R}/rebuttal_fix_judge.json"))
gj = json.load(open(f"{R}/rebuttal_g4shared_judge.json"))
st = json.load(open(f"{R}/rebuttal_student_test.json"))["Qwen/Qwen2.5-3B-Instruct"]["comparisons"]
JUDGES = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-4-31B-it"]
JLAB = ["Qwen2.5-7B", "Llama-3.1-8B", "Gemma-4-31B"]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"


def fixm(key):
    m = fa[f"{key}|ALL"]["masked"]; return m["dpo"] - m["sft"], m["ci"]


def g4m(key):
    v = ga[key]; return v["pooled"]["masked"] - v["pooled_sft"]["masked"], v["ci_masked"]


def stud(key):
    if key is None:
        return None
    c = st[key]["p"]; return 100 * c["diff"], [100 * x for x in c["ci"]]


ROWS = [  # label, colour, marker, masked, judge rates, student
    ("LLaMA-2 NLI-DPO", BLUE, "o", fixm("LLaMA-2"), [fj[f"{j} | L2DPO vs L2SFT"]["A_nontie_rate"] for j in JUDGES], stud("L2-DPO - L2-SFT")),
    ("Qwen3 NLI-DPO", ORANGE, "o", fixm("Qwen3"), [fj[f"{j} | Q3DPO vs Q3SFT"]["A_nontie_rate"] for j in JUDGES], stud("Q3-DPO - Q3-SFT")),
    ("Gemma 4 NLI-DPO", AQUA, "o", g4m("nli"), [gj[f"{j} | NLI vs SFT"]["A_nontie_rate"] for j in JUDGES], stud("G4-NLI - G4-SFT")),
    ("LLaMA-2 judge+NLI", BLUE, "D", fixm("L2:l2pool_judgenli_lm"), [fj[f"{j} | L2JN vs L2SFT"]["A_nontie_rate"] for j in JUDGES], stud("L2-JudgeNLI-LM - L2-SFT")),
    ("Qwen3 judge+NLI", ORANGE, "D", fixm("Q3:q3pool_judgenli_lm"), [fj[f"{j} | Q3JN vs Q3SFT"]["A_nontie_rate"] for j in JUDGES], stud("Q3-JudgeNLI-LM - Q3-SFT")),
    ("Gemma 4 judge+NLI", AQUA, "D", g4m("judgenli_lm"), [gj[f"{j} | JudgeNLILM vs SFT"]["A_nontie_rate"] for j in JUDGES], stud("G4-JudgeNLI-LM - G4-SFT")),
]
Y = [5.6, 4.6, 3.6, 2.0, 1.0, 0.0]  # gap between the NLI-only and judge+NLI groups

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.05), sharey=True, gridspec_kw={"wspace": 0.08})


def style(a, ref, title, xlabel):
    a.axvline(ref, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    a.set_title(title, fontsize=8, color=INK, loc="left", pad=4)
    a.set_xlabel(xlabel, fontsize=7)
    a.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.axhline(2.8, color=GRID, lw=0.6)


for (lab, c, mk, (d, ci), jr, sd), y in zip(ROWS, Y):
    ax[0].plot(ci, [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
    ax[0].plot(d, y, mk, ms=5.5, color=c, mec="white", mew=0.8, zorder=3)
    ax[0].text(ci[1] + 0.006, y, f"{d:+.3f}", va="center", fontsize=6.5, color=INK)
    for k, r in enumerate(jr):
        ax[1].plot(100 * r, y + (k - 1) * 0.22, mk, ms=4.5, color=c, mec="white", mew=0.6, zorder=3)
    ax[1].text(100 * max(jr) + 1.2, y, f"{100*min(jr):.0f}–{100*max(jr):.0f}%", va="center", fontsize=6.5, color=INK)
    if True:
        ax[2].plot(sd[1], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax[2].plot(sd[0], y, mk, ms=5.5, color=c, mec="white", mew=0.8, zorder=3)

style(ax[0], 0, "(a) Masked held-out NLI", "change vs. SFT (95% CI)")
style(ax[1], 50, "(b) LLM judges vs. SFT", "% non-tied pairs won (3 judges)")
style(ax[2], 0, "(c) Student test (3B)", "p(correct) change vs. SFT, points")
ax[0].set_xlim(-0.03, 0.19); ax[1].set_xlim(25, 68); ax[2].set_xlim(-4, 4)
ax[0].set_yticks(Y); ax[0].set_yticklabels([r[0] for r in ROWS])
ax[0].set_ylim(-0.5, 6.1)
fig.savefig("outputs/tables/fig_summary.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote outputs/tables/fig_summary.pdf")
