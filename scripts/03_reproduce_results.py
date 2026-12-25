"""Recompute the results reported in the article and supplemental tables from Data S1.

Output: output/results.txt. Section titles name the table or figure they support.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import (DATA, OUT, LABELS, BINARY, GRADED, DIMS, DIM_OF, HEALTH, ENV, SOC, USE,
                    documents, document_codes, country_table, country_scores)

lines = []


def section(title):
    lines.append("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def out(*parts):
    lines.append(" ".join(str(p) for p in parts))


def table(df):
    lines.append(df.to_string())


def frac(n, d):
    return f"{int(n)}/{int(d)} ({100 * n / d:.0f}%)"


docs, codes, ct = documents(), document_codes(), country_table()
main = docs[docs["In main analysis"] == "Yes"]

# ------------------------------------------------------------------ sample
section("Sample (Table 1, Tables S2 and S4)")
out("documents in corpus:", len(docs), "| pages:", int(docs.Pages.sum()))
out("documents in main analysis:", len(main), "| countries:", main.Country.nunique(),
    "| pages:", int(main.Pages.sum()), "| languages:", main.Language.nunique())
out("documents not in main analysis, by reason:")
table(docs["Reason not in main analysis"].value_counts())
period = pd.cut(ct.Year, [0, 2009, 2018, 2100], labels=["1991-2009", "2010-2018", "2019-2024"])
period = period.cat.add_categories("Undated").fillna("Undated")
length = pd.cut(ct.Pages, [0, 20, 80, 10 ** 6], labels=["1-20 pages", "21-80 pages", "Over 80 pages"])
income3 = ct["Income group"].replace({"Lower-middle": "Lower-middle or low", "Low": "Lower-middle or low"})
income3 = pd.Categorical(income3, ["High", "Upper-middle", "Lower-middle or low"])
language = np.where(ct.Language == "English", "English", "Other languages")
europe = np.where(ct["UN Europe"] == "Yes", "Europe", "Outside Europe")
for name, s in [("Publication period", period), ("Language", pd.Series(language, ct.index)),
                ("Length", length), ("Income group", ct["Income group"])]:
    c = pd.Series(s, index=ct.index).value_counts(sort=False)
    table(pd.DataFrame({name: c, "%": (100 * c / len(ct)).round(1)}))
q = ct.Pages.quantile([0.25, 0.5, 0.75])
out("year range:", int(ct.Year.min()), "-", int(ct.Year.max()), "| dated after 2015:", int((ct.Year > 2015).sum()), "of", int(ct.Year.notna().sum()))
out("pages per country: min", ct.Pages.min(), "max", ct.Pages.max(), "median", q[0.5], "IQR", q[0.25], "-", q[0.75])
disputed = set(main[main["Status disputed"] == "Yes"].Document)
short = set(main[main["Basis for treating as the guideline"].str.startswith("Short")].Document)
out("disputed documents:", len(disputed), "| short-form documents:", len(short),
    "in", main[main.Document.isin(short)].Country.nunique(), "countries")

# ------------------------------------------------------- coder agreement
section("Agreement between the two coders (Table S8)")


def kappa(a, b, weights=None):
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    m /= m.sum()
    e = np.outer(m.sum(1), m.sum(0))
    if weights == "quadratic":
        i, j = np.indices(m.shape)
        w = (i - j) ** 2 / (len(cats) - 1) ** 2
        return 1 - (w * m).sum() / (w * e).sum()
    po, pe = np.trace(m), np.trace(e)
    return (po - pe) / (1 - pe)


def ac1(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pi = (a.mean() + b.mean()) / 2
    pe = 2 * pi * (1 - pi)
    return (po - pe) / (1 - pe)


def agreement(d):
    a, b = d["Coder A"].values, d["Coder B"].values
    g = d[d.Topic.isin(GRADED)]
    ga, gb = g["Coder A"].values, g["Coder B"].values
    return pd.Series({
        "pairs": len(d), "graded pairs": len(g),
        "presence %": round(100 * ((a > 0) == (b > 0)).mean(), 1),
        "kappa": round(kappa(a > 0, b > 0), 2), "AC1": round(ac1(a > 0, b > 0), 2),
        "exact % (graded)": round(100 * (ga == gb).mean(), 1),
        "within one % (graded)": round(100 * (abs(ga - gb) <= 1).mean(), 1),
        "weighted kappa": round(kappa(ga, gb, "quadratic"), 2)})


codes["dimension"] = codes.Topic.map(DIM_OF)
rows = {d: agreement(codes[codes.dimension == d]) for d in DIMS}
rows["All topics"] = agreement(codes)
table(pd.DataFrame(rows).T)
dis = codes[codes["Coder A"] != codes["Coder B"]]
pres = ((dis["Coder A"] > 0) != (dis["Coder B"] > 0)).sum()
out("identical scores:", (codes["Coder A"] == codes["Coder B"]).sum(), "of", len(codes),
    f"({100 * (codes['Coder A'] == codes['Coder B']).mean():.1f}%)")
out("disagreements:", len(dis), "in", dis.Document.nunique(), "documents | on presence:", pres,
    "| both present, different level:", frac(len(dis) - pres, len(dis)),
    "| two or more levels apart:", ((dis["Coder A"] - dis["Coder B"]).abs() >= 2).sum())
f, a, b = dis.Final, dis["Coder A"], dis["Coder B"]
out("adjudicated score equals coder A:", (f == a).sum(), "| coder B:", (f == b).sum(), "| between:", ((f != a) & (f != b)).sum())
by_topic = codes.groupby("Topic", sort=False).apply(lambda d: pd.Series({
    "documents with topic (final)": (d.Final > 0).sum(),
    "presence %": round(100 * ((d["Coder A"] > 0) == (d["Coder B"] > 0)).mean(), 1),
    "AC1": round(ac1(d["Coder A"] > 0, d["Coder B"] > 0), 2),
    "same score %": round(100 * (d["Coder A"] == d["Coder B"]).mean(), 1),
    "adjudicated": (d["Coder A"] != d["Coder B"]).sum()}))
table(by_topic.loc[LABELS])

# ------------------------------------------------- coverage and specificity
C = country_scores(codes, "Final")
assert (C.loc[ct.index] == ct[LABELS]).all().all()
C = C.loc[ct.index]

section("Coverage and level by topic (Table S10, Figure 3a,b)")
lev = pd.DataFrame({f"level {k}": (C == k).sum() for k in range(4)})
lev["covered"] = (C > 0).sum()
lev["covered %"] = (100 * lev.covered / len(C)).round(0)
lev["level 2 or 3"] = (C >= 2).sum()
lev["level 3 % of covered"] = (100 * lev["level 3"] / lev.covered).round(1)
lev.loc[BINARY, ["level 2", "level 3", "level 2 or 3", "level 3 % of covered"]] = np.nan
table(lev)

section("Coverage by dimension (Table S11a, Figures 2a and 3c,d)")


def dimension_summary(S):
    rows = {}
    for d, ts in DIMS.items():
        g = [t for t in ts if t in GRADED]
        v = S[g].values.ravel()
        v = v[v > 0]
        rows[d] = {"topics": len(ts), "any covered": (S[ts] > 0).any(axis=1).sum(),
                   "all covered": (S[ts] > 0).all(axis=1).sum(),
                   "any at level 2 or 3": (S[g] >= 2).any(axis=1).sum(), "any at level 3": (S[g] == 3).any(axis=1).sum(),
                   "mean topics covered": round((S[ts] > 0).sum(axis=1).mean(), 2),
                   "covered pairs (graded)": len(v), "pairs level 1": (v == 1).sum(), "pairs level 2": (v == 2).sum(),
                   "pairs level 3": (v == 3).sum(), "pairs level 3 %": round(100 * (v == 3).mean(), 1)}
    return pd.DataFrame(rows).T


table(dimension_summary(C))
n = {"health": (C[HEALTH] > 0).sum(axis=1), "env": (C[ENV] > 0).sum(axis=1), "soc": (C[SOC] > 0).sum(axis=1), "use": (C[USE] > 0).sum(axis=1)}
a2 = {"env": (C[ENV] >= 2).sum(axis=1), "soc": (C[SOC] >= 2).sum(axis=1), "use": (C[USE] >= 2).sum(axis=1)}
out("all 13 health topics:", (n["health"] == 13).sum(), "| of these with no environmental topic:", ((n["health"] == 13) & (n["env"] == 0)).sum())
out("environmental and sociocultural:", ((n["env"] > 0) & (n["soc"] > 0)).sum(),
    "| sociocultural without environmental:", ((n["env"] == 0) & (n["soc"] > 0)).sum())
none = ct.index[(n["env"] == 0) & (n["soc"] == 0) & (n["use"] == 0)]
out("no coverage outside health:", len(none), list(none), "| pages", ct.Pages[none].min(), "-", ct.Pages[none].max())
out("countries covering all five environmental topics:", list(C.index[(C[ENV] > 0).all(axis=1)]))

section("Combinations of the three dimensions outside health (Table S11b)")
combo = pd.DataFrame({"any coverage": pd.Series(list(zip(n["env"] > 0, n["soc"] > 0, n["use"] > 0))).value_counts(),
                      "level 2 or 3": pd.Series(list(zip(a2["env"] > 0, a2["soc"] > 0, a2["use"] > 0))).value_counts()})
combo.index = [f"env={e} soc={s} use={u}" for e, s, u in combo.index]
table(combo.fillna(0).astype(int))

section("Spearman correlations of topic counts and pages (Table S11c, Figure 5a)")
v = pd.DataFrame({**n, "pages": ct.Pages})
rho = pd.DataFrame({x: {y: round(spearmanr(v[x], v[y])[0], 2) for y in v} for x in v})
table(rho)

section("Routes to level 3, environmental and sociocultural (Results, Table S18)")
routes = pd.read_csv(DATA / "level3_routes.csv")
for dim in ("Environmental", "Sociocultural"):
    r = routes[routes.dimension == dim]
    out(dim, "pairs at level 3:", len(r), "| by route:", r.route_final.value_counts().to_dict())
    by_country = r.groupby("country").route_final.apply(lambda s: "".join(sorted(set("".join(s)))))
    out("   countries:", len(by_country), "| by route:", by_country.value_counts().to_dict())

# ----------------------------------------------------------- comparisons
section("Coverage by period, income, language, region and length (Table S12, Figure 4b,c)")


def by_group(g, S=C):
    g = pd.Series(g, index=S.index)
    e, s, u = (S[ENV] > 0).sum(axis=1), (S[SOC] > 0).sum(axis=1), (S[USE] > 0).sum(axis=1)
    return pd.DataFrame({"n": g.groupby(g, observed=True).size(),
                         "env": (e > 0).groupby(g, observed=True).sum(), "soc": (s > 0).groupby(g, observed=True).sum(),
                         "use": (u > 0).groupby(g, observed=True).sum(),
                         "mean env": e.groupby(g, observed=True).mean().round(2), "mean soc": s.groupby(g, observed=True).mean().round(2),
                         "mean use": u.groupby(g, observed=True).mean().round(2),
                         "median pages": ct.Pages.groupby(g, observed=True).median()})


for g in (period, ct["Income group"], income3, language, europe, ct["FAO region"], length):
    t = by_group(g)
    for k in ("env", "soc", "use"):
        t[k + " %"] = (100 * t[k] / t.n).round(0)
    table(t)
    lines.append("")
late = period == "2019-2024"
out("2019-2024: all five environmental topics:", ((C[ENV] > 0).all(axis=1) & late).sum(),
    "| all five sociocultural topics:", ((C[SOC] > 0).all(axis=1) & late).sum(), "of", late.sum())
out("undated guidelines with environmental content:", ((n["env"] > 0) & (period == "Undated")).sum())
out("guidelines without environmental content:", (n["env"] == 0).sum(), "| of these dated before 2019:", ((n["env"] == 0) & (ct.Year < 2019)).sum())
table((100 * (C[ENV + SOC + USE] > 0).groupby(income3, observed=True).mean()).round(0).T)

section("Coverage within length groups (Tables 2 and S13, Figure 5b)")


def cell(mask, dim, S=C):
    return f"{int(((S[dim] > 0).any(axis=1) & mask).sum())}/{int(mask.sum())}"


for name, dim in (("Environmental", ENV), ("Sociocultural", SOC), ("Stated use", USE)):
    t = pd.DataFrame({L: {P: cell((period == P) & (length == L), dim) for P in ["1991-2009", "2010-2018", "2019-2024"]}
                      for L in length.cat.categories})
    out(name, "by period")
    table(t)
    t = pd.DataFrame({L: {I: cell((income3 == I) & m, dim) for I in income3.categories}
                      for L, m in [("All lengths", ct.Pages > 0), ("1-20 pages", ct.Pages <= 20), ("Over 20 pages", ct.Pages > 20),
                                   ("21-80 pages", length == "21-80 pages"), ("Over 80 pages", length == "Over 80 pages")]})
    out(name, "by income group")
    table(t)

section("Difference between 2019-2024 and 2010-2018, observed and length-standardised (Figure 5c, Table S14b)")
WEIGHTS = np.array([21, 29, 30]) / 80  # lengths of the 80 guidelines dated 2010-2024 in the main analysis


def period_difference(S, meta):
    p = pd.cut(meta.Year, [0, 2009, 2018, 2100], labels=["pre", "mid", "late"])
    L = pd.cut(meta.Pages, [0, 20, 80, 10 ** 6], labels=[0, 1, 2])
    e = (S[ENV] > 0).any(axis=1)
    observed = 100 * (e[p == "late"].mean() - e[p == "mid"].mean())
    standardised = 100 * sum(w * (e[(p == "late") & (L == k)].mean() - e[(p == "mid") & (L == k)].mean()) for k, w in enumerate(WEIGHTS))
    counts = [f"{int(e[p == k].sum())}/{int((p == k).sum())}" for k in ("pre", "mid", "late")]
    return counts, round(observed, 1), round(standardised, 1)


out("weights check:", pd.crosstab(period, length).loc[["2010-2018", "2019-2024"]].sum().tolist())

section("Sensitivity to document selection and coder (Table S14, Figure 5d)")


def analysis(label, keep_docs, column):
    d = codes[codes.Document.isin(keep_docs)]
    S = country_scores(d, column)
    kept = main[main.Document.isin(keep_docs)]
    meta = pd.DataFrame({"Pages": kept.groupby("Country").Pages.sum()}).join(ct[["Year", "UN Europe"]])
    S, meta = S.loc[meta.index], meta
    e, s, u = (S[ENV] > 0).any(axis=1), (S[SOC] > 0).any(axis=1), (S[USE] > 0).any(axis=1)
    more = (S[ENV] >= 2).sum(axis=1) > (S[SOC] >= 2).sum(axis=1)
    eur = meta["UN Europe"] == "Yes"
    allh = (S[HEALTH] > 0).all(axis=1)
    counts, obs, std = period_difference(S, meta)
    return {"documents": len(keep_docs), "countries": len(S), "env": frac(e.sum(), len(S)), "soc": frac(s.sum(), len(S)),
            "use": frac(u.sum(), len(S)), "before 2010": counts[0], "2010-2018": counts[1], "2019-2024": counts[2],
            "observed pp": obs, "standardised pp": std,
            "more env, Europe": f"{int((more & eur).sum())}/{int(eur.sum())}",
            "more env, elsewhere": f"{int((more & ~eur).sum())}/{int((~eur).sum())}",
            "no env / all health": f"{int((allh & ~e).sum())}/{int(allh.sum())}",
            "env level 3": int((S[ENV] == 3).any(axis=1).sum()), "soc level 3": int((S[SOC] == 3).any(axis=1).sum()),
            "fat quality level 3": int((S["Fat quality"] == 3).sum()),
            "processed foods level 3": int((S["Processed and ultra-processed foods"] == 3).sum())}


every = set(main.Document)
sens = pd.DataFrame({
    "Main analysis": analysis("main", every, "Final"),
    "Without disputed": analysis("", every - disputed, "Final"),
    "Without short-form": analysis("", every - short, "Final"),
    "Without both": analysis("", every - disputed - short, "Final"),
    "Coder A alone": analysis("", every, "Coder A"),
    "Coder B alone": analysis("", every, "Coder B")})
table(sens)
for coder in ("Coder A", "Coder B"):
    S = country_scores(codes, coder).loc[ct.index]
    more = (S[ENV] >= 2).sum(axis=1) > (S[SOC] >= 2).sum(axis=1)
    out(coder, "more environmental than sociocultural topics at level 2 or 3:", list(S.index[more]))

section("Environmental and sociocultural topics with actionable advice (Table S15, Figures 4d and S2)")
ea, sa = a2["env"], a2["soc"]
more = ea > sa
out("more environmental:", more.sum(), "| more sociocultural:", (ea < sa).sum(), "| equal and positive:", ((ea == sa) & (ea > 0)).sum(),
    list(C.index[(ea == sa) & (ea > 0)]), "| neither:", ((ea == 0) & (sa == 0)).sum())
table(pd.DataFrame({"year": ct.Year, "pages": ct.Pages, "income": ct["Income group"], "env": ea, "soc": sa})[more])
table(pd.crosstab(pd.Series(europe, ct.index), length, values=more, aggfunc="sum").astype(int).astype(str) + "/" +
      pd.crosstab(pd.Series(europe, ct.index), length).astype(str))
outside = (pd.Series(europe, ct.index) == "Outside Europe") & (ea > 0)
out("outside Europe with actionable environmental advice:", outside.sum(), "| more sociocultural:", (outside & (sa > ea)).sum(), "| equal:", (outside & (sa == ea)).sum())
high = ct["Income group"] == "High"
table(pd.DataFrame({"env": ea[high], "soc": sa[high]}).groupby(pd.Series(europe, ct.index)[high]).agg(["size", "mean"]).round(2))

text = "\n".join(lines) + "\n"
(OUT / "results.txt").write_text(text, encoding="utf-8")
print(text)
