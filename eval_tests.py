"""Tests 1-4: class balance proof, dumb baseline, per-class recall, feature sanity."""
import json, warnings
from collections import Counter, defaultdict
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
import scipy.sparse as sp
from prepare_dataset import TEXT_FIELDS

DATA = r"C:\Users\jahan\Desktop\Data\otx_predictor\output"
df = pd.read_parquet(f"{DATA}\\pulses.parquet")
m = joblib.load(f"{DATA}\\model.pkl")

GRP_COLS = m["group_columns"]
NUM_COLS = m["numeric_cols"]
# text must match the training pipeline exactly (scrubbed, no adversary)
df["text"] = df[TEXT_FIELDS].fillna("").agg(" ".join, axis=1)

def true_label(row, cols):
    for c in cols:
        if row[c] > 0:
            return c
    return None

print("=" * 70)
print("TEST 1: Does class balancing change what the model sees?")
print("=" * 70)
train = df[df["split_random"] == "train"]
dist = {c: int(train[c].sum()) for c in GRP_COLS if train[c].sum() > 0}
total = sum(dist.values())
top = sorted(dist.items(), key=lambda x: -x[1])
print(f"\nTraining set: {len(train)} pulses, {len(dist)} groups present")
print(f"\nRAW counts (before balancing) - top 6:")
for c, n in top[:6]:
    print(f"  {c:10s} {n:5d}  ({n/total:.1%})")
print(f"  ... ({len(top)-6} more groups, tail = {sum(n for _,n in top[6:])} pulses)")
play_raw = dist.get("g_G1040", 0) / total
print(f"  Play share (raw): {play_raw:.1%}")

# Effective contribution under class_weight='balanced': each class's weight
# = total/(n_classes * count). Normalized share the optimizer pays attention to.
n_classes = len(GRP_COLS)
norm = 0.0
weighted = {}
for c in GRP_COLS:
    cnt = float(train[c].sum())
    w = (len(train) / (n_classes * cnt)) if cnt > 0 else 0.0
    weighted[c] = w
    norm += w
wshare = {c: w / norm for c, w in weighted.items()}
print(f"\nEFFECTIVE weight share under class_weight='balanced' - top 6:")
for c, _ in top[:6]:
    print(f"  {c:10s} {wshare[c]:5.1%}")
print(f"  Play weighted share: {wshare.get('g_G1040', 0):.1%}")
print(f"  -> raw {play_raw:.1%} vs weighted {wshare.get('g_G1040',0):.1%}")

print()
print("=" * 70)
print("TEST 2: Dumb baseline vs model on held-out test split")
print("=" * 70)
test = df[df["split_random"] == "test"].copy()
true = [true_label(r, GRP_COLS) for _, r in test.iterrows()]
truth = [t for t in true if t]
labeled = len(truth)
maj = Counter(truth).most_common(1)[0]
maj_cls, maj_n = maj
dumb_acc = maj_n / labeled
print(f"\nTest set: {len(test)} pulses, {labeled} with a true group label")
print(f"Majority class = {maj_cls} ({maj_n}/{labeled} = {dumb_acc:.1%})")
print(f"Dumb baseline (always guess {maj_cls}): {dumb_acc:.1%}")

X_text = m["vectorizer"].transform(test["text"].tolist())
num_df = pd.DataFrame(test[NUM_COLS], columns=NUM_COLS)
X_num = m["scaler"].transform(num_df)
X = sp.hstack([X_text, sp.csr_matrix(X_num)]).tocsr()
proba = m["groups"].predict_proba(X)
pred_idx = np.argmax(proba, axis=1)
pred_cls = [GRP_COLS[i] for i in pred_idx]

acc = sum(1 for t, p in zip(true, pred_cls) if t and t == p) / labeled
correct_maj = sum(1 for t, p in zip(true, pred_cls) if t and t == p and p == maj_cls)
print(f"\nModel top-1 accuracy: {acc:.1%}")
print(f"  of which predicting {maj_cls}: {correct_maj} (i.e. {acc*labeled - correct_maj:.0f} correct on other classes)")
print(f"Margin over dumb baseline: {acc - dumb_acc:+.1%}")
print(f"PASS if margin is meaningful (>~5pts): {'YES' if acc - dumb_acc >= 0.05 else 'NO'}")

print()
print("=" * 70)
print("TEST 3: Per-class recall (groups, test split)")
print("=" * 70)
correct = defaultdict(int)
totalc = defaultdict(int)
for t, p in zip(true, pred_cls):
    if t is None:
        continue
    totalc[t] += 1
    if t == p:
        correct[t] += 1
print(f"\n{'Group':10s} {'Recall':>8s} {'Correct':>8s} {'Support':>8s}")
rows = sorted(totalc.items(), key=lambda x: -x[1])
for g, n in rows:
    r = correct[g] / n
    flag = ""
    if n >= 10 and r == 0.0:
        flag = "  <-- FAIL: support>=10 but 0% recall"
    print(f"{g:10s} {r:>7.1%} {correct[g]:>8d} {n:>8d}{flag}")
low = [g for g, n in rows if n >= 10 and correct[g] / n == 0.0]
print(f"\nNon-Play/Disco groups with support>=10 that hit 0%: {low if low else 'none'}")

print()
print("=" * 70)
print("TEST 4: Feature sanity - can text features distinguish classes?")
print("=" * 70)
from sklearn.feature_extraction.text import TfidfVectorizer
for grp in ["g_G0094", "g_G1040"]:  # Kimsuky vs Play
    sub = df[(df[grp] == 1)]
    sub = sub[sub["split_random"] == "train"]
    if len(sub):
        print(f"\n--- {grp} ({len(sub)} train pulses) ---")
        for _, r in sub.head(2).iterrows():
            name = str(r["name"])[:80]
            desc = str(r["description"]).replace("\n", " ")[:150]
            print(f"  name: {name}")
            print(f"  desc: {desc}")
            print(f"  ioc types: domain={r['n_domain']} ipv4={r['n_ipv4']} sha256={r['n_filehash_sha256']} url={r['n_url']} email={r['n_email']}")

# Distinctive tokens per class (top TF-IDF mean)
vec = TfidfVectorizer(max_features=5000, stop_words="english",
                      token_pattern=r"\b[a-z0-9_]{2,}\b")
M = vec.fit_transform(df["text"].tolist())
feat = np.asarray(vec.get_feature_names_out())
print("\nMost distinctive tokens per group (mean TF-IDF):")
for grp in ["g_G0094", "g_G1040", "g_G0022"]:
    sub = df[(df[grp] == 1) & (df["split_random"] == "train")]
    if len(sub) < 3:
        continue
    idx = list(sub.index)
    mean = np.asarray(M[idx].mean(axis=0)).ravel()
    top = feat[np.argsort(mean)[-10:]][::-1]
    print(f"  {grp}: {', '.join(top)}")
print("\nDONE")
