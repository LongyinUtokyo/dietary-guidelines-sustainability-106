"""Build the final document-level and country-level codes.

Rule: where the two coders agree, the shared score is final; where they differ,
the author's adjudication is final. Three agreed scores were corrected after the
validation review, and one adjudication was revised on 18 December 2026.
The script checks the result against the scores published in Data S1.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from common import DATA, OUT, KEY, LABELS, document_codes, country_table, country_scores

codes = document_codes().rename(columns={"Coder A": "A", "Coder B": "B"})
codes["key"] = list(zip(codes["Document"], codes["Topic"].map(KEY)))


def lookup(file, column):
    d = pd.read_csv(DATA / file, encoding="utf-8-sig")
    return {(r.doc_id, r.topic): int(getattr(r, column)) for r in d.itertuples()}


adjudicated = lookup("adjudication_decisions.csv", "final_code")
adjudicated.update(lookup("adjudication_revisions.csv", "revised"))
corrected = lookup("validation_corrections.csv", "corrected")

final, source = [], []
for r in codes.itertuples():
    if r.key in corrected:
        assert r.A == r.B, r.key  # corrections apply to agreed scores only
        final.append(corrected[r.key]); source.append("corrected after validation")
    elif r.A == r.B:
        final.append(r.A); source.append("coders agreed")
    else:
        final.append(adjudicated[r.key]); source.append("adjudicated")
codes["final_rebuilt"], codes["source_rebuilt"] = final, source

assert (codes["final_rebuilt"] == codes["Final"]).all(), "document-level scores differ from Data S1"
rebuilt = country_scores(codes, "final_rebuilt")
published = country_table()[LABELS]
assert (rebuilt.loc[published.index] == published).all().all(), "country-level scores differ from Data S1"

codes.drop(columns=["key", "final_rebuilt", "source_rebuilt"]).rename(columns={"A": "Coder A", "B": "Coder B"}).to_csv(OUT / "final_codes_document_long.csv", index=False)
rebuilt.to_csv(OUT / "final_codes_country_wide.csv")
print(pd.Series(source).value_counts().to_string())
print(f"{len(codes)} document-topic pairs and {rebuilt.size} country-topic scores match Data S1")
