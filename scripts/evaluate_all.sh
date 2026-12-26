#!/usr/bin/env bash
# All error counts behind the paper's tables and figures: about one hour on an RTX A5000.
# Run from the repository root; the counts go to results/ (docs/evaluation.md).
set -euo pipefail
NEURAL=$(ls checkpoints/*.pt)
python -m statefulnrx.evaluate --sets 2dmrs 1dmrs --receivers $NEURAL --out results/main.npz
python -m statefulnrx.evaluate --sets '*-snr*' --receivers $NEURAL lmmse genie-lmmse --out results/snr.npz
python -m statefulnrx.evaluate --sets '*-speed[0-9]*' --receivers $NEURAL --out results/speed.npz
python -m statefulnrx.evaluate --sets '*-tdle' '*-delay600' 1dmrs-128slots --receivers $NEURAL --out results/other_conditions.npz
python scripts/analyze_states.py
