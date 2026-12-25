"""Human validation of the scores on which the two coders agreed.

Part 1 redraws the stratified random sample (seed 20261212) and checks it
against the sample that the author assessed. Part 2 computes the agreement
between the author's first-pass scores and the coders' scores (Table S9).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import random
import numpy as np
import pandas as pd
from common import DATA, OUT, KEY, BINARY, DIM_OF, document_codes

SEED = 20261212
# Sample size per stratum (dimension group, score); "all" takes every pair.
ALLOCATION = {
    ("Environmental", 3): "all", ("Sociocultural", 3): "all", ("Stated use", 3): 15, ("Health (both)", 3): 17,
    ("Health: Foundational", 2): 12, ("Health: Foods", 2): 12, ("Environmental", 2): 12,
    ("Sociocultural", 2): 12, ("Stated use", 2): 12,
    ("Health: Foundational", 1): "all", ("Stated use", 1): "all", ("Health: Foods", 1): 10,
    ("Environmental", 1): 10, ("Sociocultural", 1): 11,
    ("Environmental", 0): 25, ("Sociocultural", 0): 20, ("Stated use", 0): 15, ("Health (both)", 0): 10,
    ("Form items", 0): 5, ("Form items", 1): 10,
}
DIM_NAME = {"Health - foundational": "Health: Foundational", "Health - foods": "Health: Foods"}


def stratum(topic, score):
    if topic in BINARY:
        return ("Form items", score)
    d = DIM_NAME.get(DIM_OF[topic], DIM_OF[topic])
    if d.startswith("Health") and score in (0, 3):
        d = "Health (both)"
    return (d, score)


# ---- Part 1: redraw the sample ------------------------------------------------
codes = document_codes().rename(columns={"Coder A": "A", "Coder B": "B"})
agreed = codes[codes.A == codes.B].copy()
agreed["topic"] = agreed["Topic"].map(KEY)
pools = {}
for r in agreed.itertuples():
    pools.setdefault(stratum(r.Topic, r.A), []).append((r.Document, r.topic))
assert set(pools) == set(ALLOCATION)

rng = random.Random(SEED)
drawn = []
for k in sorted(ALLOCATION):
    pool = sorted(pools[k])
    n = len(pool) if ALLOCATION[k] == "all" else ALLOCATION[k]
    drawn += pool if n >= len(pool) else rng.sample(pool, n)

sample = pd.read_csv(DATA / "validation_sample.csv", encoding="utf-8-sig")
assert set(drawn) == set(zip(sample.doc_id, sample.topic)), "redrawn sample differs from the assessed sample"
print(f"agreed pairs: {len(agreed)}; sample redrawn with seed {SEED}: {len(drawn)} pairs, identical to the assessed sample")

# ---- Part 2: agreement between the author and the coders ----------------------
first = pd.read_csv(DATA / "validation_first_pass.csv", encoding="utf-8-sig")
v = sample.merge(first[["val_id", "validator_code"]], on="val_id")
v = v.rename(columns={"final": "coded", "validator_code": "author"})
v["graded"] = ~v["topic"].isin([KEY[t] for t in BINARY])
v["exact"] = v.coded == v.author
v["within_one"] = (v.coded - v.author).abs() <= 1
v["presence"] = (v.coded > 0) == (v.author > 0)
v["two_apart"] = (v.coded - v.author).abs() >= 2
v["actionable"] = (v.coded >= 2) == (v.author >= 2)


def weighted(d, col):
    """Stratified estimate with a normal 95% interval and finite-population correction."""
    g = d.groupby(["stratum", "stratum_score"]).agg(N=("stratum_N", "first"), n=("val_id", "size"), p=(col, "mean"))
    w = g.N / g.N.sum()
    est = (w * g.p).sum()
    se = np.sqrt((w ** 2 * (1 - g.n / g.N) * g.p * (1 - g.p) / (g.n - 1).clip(lower=1)).sum())
    return 100 * est, 100 * max(est - 1.96 * se, 0), 100 * min(est + 1.96 * se, 1)


lines = []


def report(label, d, col):
    e, lo, hi = weighted(d, col)
    lines.append(f"{label}: {e:.1f}% (95% CI {lo:.1f}-{hi:.1f}); unweighted {int(d[col].sum())}/{len(d)}")


report("Exact score, all 260 pairs", v, "exact")
report("Within one level", v, "within_one")
report("Presence (0 against 1-3)", v, "presence")
report("Two or more levels apart", v, "two_apart")
report("At least level 2 (graded pairs only)", v[v.graded], "actionable")
blind = v[~v.val_id.isin([f"V{i:03d}" for i in range(1, 9)])]  # the first eight pairs were a trial with visible scores
report("Exact score, 252 blinded pairs", blind, "exact")
lines.append("Blinded pairs by coded score (author's score in columns):")
lines.append(pd.crosstab(blind.coded, blind.author).to_string())

review = pd.read_csv(DATA / "validation_review.csv", encoding="utf-8-sig")
changed = review[review.coded != review.final_code]
lines.append(f"Unblinded review of {len(review)} mismatches: {len(review) - len(changed)} scores retained, {len(changed)} corrected")
lines.append(changed[["doc_id", "country", "topic", "coded", "final_code"]].to_string(index=False))

text = "\n".join(lines)
(OUT / "validation_results.txt").write_text(text + "\n", encoding="utf-8")
print(text)
