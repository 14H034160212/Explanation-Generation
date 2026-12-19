#!/bin/bash
# Regenerates the paper's tables and Figure 1 from the released outputs and checks them against the paper.
# CPU only, under a minute:  pip install -r requirements/tables.txt && bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
$PY scripts/iclr2027/check_reproduction.py
$PY scripts/iclr2027/summary_figure.py
