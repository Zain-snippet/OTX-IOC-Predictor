"""Sweep min_confidence thresholds for the GROUP classifier on the VALID split
(never test - this is model tuning, not final evaluation) and report the
precision/recall/coverage tradeoff at each floor, so you pick a number based
on real numbers instead of a guess.

Run from the otx_predictor project root:
    python threshold_sweep.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = "output"
df = pd.read_parquet(f"{DATA}/pulses.parquet")
m = joblib.load(f"{DATA}/model.pkl")

GRP_COLS = m["group_columns"]
NUM_COLS = m["numeric_cols"]
df["text"] = df["name"].fillna("") + " " + df["description"].fillna("")

valid = df[df["split_random"] == "valid"]
X_text = m["vectorizer"].transform(valid["text"])
X_num = m["scaler"].transform(valid[NUM_COLS])
X_valid = sp.hstack([X_text, sp.csr_matrix(X_num)]).tocsr()
y_valid = valid[GRP_COLS].values

proba = m["groups"].predict_proba(X_valid)

print(f"{'floor':>6} {'coverage':>10} {'precision@top1':>16} {'recall@top1':>14} {'n_confident':>12}")
for floor in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    correct = 0
    confident = 0
    total_with_label = 0
    for i in range(len(valid)):
        true = set(np.where(y_valid[i] == 1)[0])
        if not true:
            continue
        total_with_label += 1
        best_idx = int(np.argmax(proba[i]))
        best_p = proba[i][best_idx]
        if best_p >= floor:
            confident += 1
            if best_idx in true:
                correct += 1
    precision = correct / confident if confident else float("nan")
    recall = correct / total_with_label if total_with_label else float("nan")
    coverage = confident / total_with_label if total_with_label else float("nan")
    print(f"{floor:>6.2f} {coverage:>10.1%} {precision:>16.1%} {recall:>14.1%} {confident:>12d}")

print(f"\n(valid set has {sum(1 for i in range(len(valid)) if y_valid[i].sum()>0)} labeled pulses - small, so treat this as directional, not exact)")
