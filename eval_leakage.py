"""Leakage check: does the model lean on actor names written in the text?

Scrubs all known group + software names out of description/name/adversary,
then reruns Test 2 (accuracy vs dumb baseline) and Test 4 (distinctive tokens)
to see whether performance holds or collapses toward the baseline.
"""
import json, re, warnings
from collections import Counter
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
import scipy.sparse as sp
from prepare_dataset import TEXT_FIELDS, build_name_scrubber

DATA = r"C:\Users\jahan\Desktop\Data\otx_predictor\output"
df = pd.read_parquet(f"{DATA}\\pulses.parquet")
m = joblib.load(f"{DATA}\\model.pkl")
classes = json.load(open(f"{DATA}\\classes.json", encoding="utf-8"))

GRP_COLS = m["group_columns"]
NUM_COLS = m["numeric_cols"]

# Build scrub list from real group/software names
names = [g["name"] for g in classes["groups"]] + [s["name"] for s in classes["software"]]
# sort longest-first so multiword names match before their parts
names = sorted(names, key=len, reverse=True)
scrub_pat = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE)

def scrub(text):
    return scrub_pat.sub("[REDACTED]", text)

def true_label(row, cols):
    for c in cols:
        if row[c] > 0:
            return c
    return None

def build_features(sub):
    X_text = m["vectorizer"].transform(sub["text"].tolist())
    num_df = pd.DataFrame(sub[NUM_COLS], columns=NUM_COLS)
    X_num = m["scaler"].transform(num_df)
    return sp.hstack([X_text, sp.csr_matrix(X_num)]).tocsr()

test = df[df["split_random"] == "test"].copy()
true = [true_label(r, GRP_COLS) for _, r in test.iterrows()]
truth = [t for t in true if t]
labeled = len(truth)
maj_cls, maj_n = Counter(truth).most_common(1)[0]
dumb = maj_n / labeled
print(f"Test set: {len(test)} pulses, {labeled} labeled | dumb baseline = {dumb:.1%}")

def evaluate(sub_text, label):
    X = build_features(sub_text)
    proba = m["groups"].predict_proba(X)
    pred = [GRP_COLS[i] for i in np.argmax(proba, axis=1)]
    acc = sum(1 for t, p in zip(true, pred) if t and t == p) / labeled
    # how much of the accuracy is just getting the majority class right?
    nonmaj_correct = sum(1 for t, p in zip(true, pred) if t and t == p and p != maj_cls)
    print(f"\n[{label}]")
    print(f"  top-1 accuracy: {acc:.1%}  (margin over dumb baseline: {acc - dumb:+.1%})")
    print(f"  correct non-majority predictions: {nonmaj_correct}")
    return acc, pred

# BEFORE (normal text, already scrubbed upstream by prepare_dataset)
df["text"] = df[TEXT_FIELDS].fillna("").agg(" ".join, axis=1)
acc_before, _ = evaluate(df[df["split_random"] == "test"], "BEFORE extra scrubbing")

# AFTER (scrub again - should be a no-op now that prepare_dataset scrubs)
df["text"] = df[TEXT_FIELDS].fillna("").agg(" ".join, axis=1).map(scrub)
acc_after, pred_after = evaluate(df[df["split_random"] == "test"], "AFTER extra scrubbing")

print("\n" + "=" * 60)
print("Test 4 (distinctive tokens) AFTER scrubbing:")
print("=" * 60)
from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(max_features=5000, stop_words="english",
                      token_pattern=r"\b[a-z0-9_]{2,}\b")
M = vec.fit_transform(df["text"].tolist())
feat = np.asarray(vec.get_feature_names_out())
for grp in ["g_G0094", "g_G1040", "g_G0022"]:
    sub = df[(df[grp] == 1) & (df["split_random"] == "train")]
    if len(sub) < 3:
        continue
    idx = list(sub.index)
    mean = np.asarray(M[idx].mean(axis=0)).ravel()
    top = feat[np.argsort(mean)[-10:]][::-1]
    print(f"  {grp}: {', '.join(top)}")

# Sample of scrubbed text to sanity-check the scrub didn't nuke everything
print("\nSample scrubbed description:")
print("  " + df[df["split_random"] == "test"].iloc[0]["text"][:200])

print("\n" + "=" * 60)
print(f"SUMMARY: acc before = {acc_before:.1%}, after extra scrub = {acc_after:.1%}, "
      f"dumb baseline = {dumb:.1%}")
if acc_after - dumb <= 0.05:
    print("=> CRATERED: model leans on name-matching even on scrubbed text "
          "(or trained on unscrubbed text).")
elif acc_after >= acc_before - 0.10:
    print("=> HOLDS: real behavioral signal; extra scrubbing is a no-op "
          "(training text already scrubbed).")
else:
    print("=> PARTIAL: some leakage, some real signal.")
