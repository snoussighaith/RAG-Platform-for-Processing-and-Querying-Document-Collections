"""Étape 15c : (1) fiabilité du juge LLM, mesurée sur l'échantillon de 40 réponses annoté par
une référence (humain si disponible, sinon annotation Claude) ; (2) exactitude et fidélité des
4 systèmes (2 stratégies x 2 LLM) d'après le juge ; (3) comparaisons appariées avec IC bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--version", default="", help="'' = jugements v1 ; 'v2' = jugements_v2 (prompt d'exactitude révisé)")
args = parser.parse_args()
TAG = f"_{args.version}" if args.version else ""                      # suffixe des fichiers produits
RES, SEED = Path("results"), 42
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

jug = pd.DataFrame([json.loads(l) for l in open(RES / f"jugements{TAG}_{args.machine}.jsonl", encoding="utf-8")])
gen = pd.DataFrame([json.loads(l) for l in open(RES / f"generations_{args.machine}.jsonl", encoding="utf-8")])
cles = ["question_id", "modele_llm", "strategie"]
print(f"Jugements : {len(jug)} / générations : {len(gen)} | sorties invalides du juge : "
      f"{int(((jug['exactitude'] == 'erreur_juge') | (jug['fidelite'] == 'erreur_juge')).sum())}")
assert len(jug) == len(gen), "le juge n'a pas fini : relance juger_reponses.py"

# =====================================================================
# 1. Fiabilité du juge sur l'échantillon de 40 réponses
# =====================================================================
ech = pd.read_csv(RES / f"annotation_cles_{args.machine}.csv")
humain = Path("data/processed") / f"annotation_feuille_{args.machine}.csv"
ref_nom = None
if humain.exists():
    h = pd.read_csv(humain, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    if (h["humain_exactitude"].str.strip() != "").sum() >= 20:
        ref = h[h["humain_exactitude"].str.strip() != ""][["id_eval", "humain_exactitude", "humain_fidelite"]]
        ref.columns = ["id_eval", "ref_exactitude", "ref_fidelite"]
        ref_nom = "humain"
if ref_nom is None:
    c = pd.read_csv(RES / f"annotation_{args.machine}.csv", encoding="utf-8-sig")
    ref = c[["id_eval", "claude_exactitude", "claude_fidelite"]]
    ref.columns = ["id_eval", "ref_exactitude", "ref_fidelite"]
    ref_nom = "claude (LLM, PAS une annotation humaine)"
comp = ech.merge(ref, on="id_eval").merge(jug[cles + ["exactitude", "fidelite"]], on=cles)
print(f"\n=== 1. FIABILITÉ DU JUGE ({jug['juge'].iloc[0]}, jugements {args.version or 'v1'}) | référence : {ref_nom} | n = {len(comp)} ===")


def accord(df, a, b):
    df = df[(df[a] != "erreur_juge") & (df[b] != "erreur_juge")]
    if len(df) < 2:
        return len(df), float("nan"), float("nan")
    k = cohen_kappa_score(df[a], df[b]) if df[a].nunique() + df[b].nunique() > 2 else float("nan")
    return len(df), round(float((df[a] == df[b]).mean()), 3), round(float(k), 3)


lignes = []
for groupe, d in [("tous", comp)] + list(comp.groupby("modele_llm")):
    for dim in ["exactitude", "fidelite"]:
        n, acc, k = accord(d, f"ref_{dim}", dim)
        lignes.append({"reponses_de": groupe, "dimension": dim, "n": n, "accord_brut": acc, "kappa_cohen": k})
fiab = pd.DataFrame(lignes)
fiab.to_csv(RES / f"fiabilite_juge{TAG}_{args.machine}.csv", index=False)
print(fiab.to_string(index=False))
for dim in ["exactitude", "fidelite"]:
    print(f"\nMatrice de confusion {dim} (lignes = référence, colonnes = juge) :")
    print(pd.crosstab(comp[f"ref_{dim}"], comp[dim]).to_string())
desac = comp[(comp["ref_exactitude"] != comp["exactitude"]) | (comp["ref_fidelite"] != comp["fidelite"])]
desac[["id_eval", "question_id", "modele_llm", "strategie", "ref_exactitude", "exactitude",
       "ref_fidelite", "fidelite"]].to_csv(RES / f"desaccords_juge{TAG}_{args.machine}.csv", index=False)
print(f"\nDésaccords : {len(desac)} -> results/desaccords_juge{TAG}_{args.machine}.csv")

# =====================================================================
# 2. Résultats des 4 systèmes (d'après le juge)
# =====================================================================
SCORE_EX = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "refus": 0.0}
SCORE_FI = {"supported": 1.0, "partially_supported": 0.5, "not_supported": 0.0}
jug["score_exactitude"] = jug["exactitude"].map(SCORE_EX)          # erreur_juge -> NaN (exclu)
jug["score_fidelite"] = jug["fidelite"].map(SCORE_FI)              # refus ('na') -> NaN (exclu)
rep = jug[jug["type"] != "hors_corpus"]


def ic95(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(SEED)
    m = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


res = []
for (llm, strat), g in jug.groupby(["modele_llm", "strategie"], sort=False):
    r = g[g["type"] != "hors_corpus"]
    hc = g[g["type"] == "hors_corpus"]
    nr = r[~r["refus"]]
    lo, hi = ic95(r["score_exactitude"])
    res.append({"llm": llm, "strategie": strat, "n_repondables": len(r),
                "correct": round((r["exactitude"] == "correct").mean(), 3),
                "partiel": round((r["exactitude"] == "partial").mean(), 3),
                "incorrect": round((r["exactitude"] == "incorrect").mean(), 3),
                "refus_a_tort": round((r["exactitude"] == "refus").mean(), 3),
                "score_exactitude": round(r["score_exactitude"].mean(), 3), "ic95": f"[{lo:.2f};{hi:.2f}]",
                "fidele_total": round((nr["fidelite"] == "supported").mean(), 3),
                "non_fidele": round((nr["fidelite"] == "not_supported").mean(), 3),
                "refus_hors_corpus": f"{int(hc['refus'].sum())}/{len(hc)}"})
res = pd.DataFrame(res)
res.to_csv(RES / f"generation_resultats{TAG}_{args.machine}.csv", index=False)
print("\n=== 2. RÉSULTATS PAR SYSTÈME (questions répondables, jeu principal + confirmation ; d'après le juge) ===")
print(res.to_string(index=False))

# =====================================================================
# 3. Comparaisons appariées (mêmes questions) sur le score d'exactitude
# =====================================================================
piv = rep.pivot_table(index="question_id", columns=["modele_llm", "strategie"], values="score_exactitude")
llms = list(dict.fromkeys(rep["modele_llm"]))
comparaisons = [((l, "rrf_rerank"), (l, "bm25")) for l in llms] + \
               [((llms[1], s), (llms[0], s)) for s in ["bm25", "rrf_rerank"]] if len(llms) == 2 else []
lignes = []
for a, b in comparaisons:
    d = (piv[a] - piv[b]).dropna().to_numpy()
    lo, hi = ic95(d)
    lignes.append({"comparaison": f"{a[0]}/{a[1]} - {b[0]}/{b[1]}", "n": len(d), "delta": round(d.mean(), 3),
                   "ic95": f"[{lo:+.2f};{hi:+.2f}]", "ic_contient_0": bool(lo <= 0 <= hi)})
cp = pd.DataFrame(lignes)
cp.to_csv(RES / f"generation_comparaisons{TAG}_{args.machine}.csv", index=False)
print("\n=== 3. COMPARAISONS APPARIÉES DU SCORE D'EXACTITUDE (si l'IC contient 0 : non démontré) ===")
print(cp.to_string(index=False))