"""Étape 13a : comparer les candidats de retrieval et appliquer une règle de décision fixée à l'avance."""
import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
args = parser.parse_args()

# --- Paramètres identiques à l'étape 12 (ne pas modifier) ---
K, K_RRF, N_FUSION, N_RERANK, SEED = 5, 60, 50, 20, 42
MODELES = ["model_b", "model_d_optionnel"]
STRATEGIES = ["fixed_100_o20", "fixed_200_o40", "sent_150"]
CANDIDATS = ["bm25", "bm25_rerank", "dense_rerank", "rrf_rerank"]   # ordre de complexité croissante
PRIMAIRE = ("model_b", "sent_150")

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
torch.manual_seed(SEED)
DEVICE = cfg["embeddings"].get("device", "cpu")
PROC, EVAL, RES, EMB = Path("data/processed"), Path("data/eval"), Path("results"), Path("indexes/embeddings")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)


def ic95(valeurs):
    """IC bootstrap 95 % de la moyenne (rééchantillonnage des questions, graine fixe)."""
    v = np.asarray(valeurs, dtype=float)
    rng = np.random.default_rng(SEED)
    moy = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return np.percentile(moy, [2.5, 97.5])


# =====================================================================
# 1. Résultats anglais (étape 12) : tableau des candidats
# =====================================================================
dfq = pd.read_csv(RES / f"hybride_questions_{args.machine}.csv")
dfq = dfq[dfq["variante"].isin(CANDIDATS)]
tab = (dfq.groupby(["modele", "strategie", "variante"], sort=False)
          .agg(n=("question_id", "size"), recall5=("recall@5", "mean"), mrr10=("mrr@10", "mean"),
               ndcg5=("ndcg@5", "mean"), echecs=("recall@5", lambda s: int((s == 0).sum())),
               lat_ms=("latence_ms", "median"))
          .round(3).reset_index())
print("=== 1. CANDIDATS (questions anglaises, n=42) ===")
print(tab.to_string(index=False))

# =====================================================================
# 2. Comparaisons appariées entre candidats
# =====================================================================
COMPARAISONS = [("bm25_rerank", "bm25"), ("dense_rerank", "bm25_rerank"),
                ("rrf_rerank", "bm25_rerank"), ("rrf_rerank", "dense_rerank")]
comp = []
for (cle, strat), g in dfq.groupby(["modele", "strategie"], sort=False):
    for a, b in COMPARAISONS:
        ligne = {"modele": cle, "strategie": strat, "comparaison": f"{a} - {b}"}
        for met in ["recall@5", "mrr@10", "ndcg@5"]:
            piv = g.pivot(index="question_id", columns="variante", values=met)
            d = (piv[a] - piv[b]).to_numpy()
            lo, hi = ic95(d)
            ligne[f"d_{met}"] = f"{d.mean():+.3f} [{lo:+.2f};{hi:+.2f}]"
        comp.append(ligne)
comp = pd.DataFrame(comp)
comp.to_csv(RES / f"choix_comparaisons_{args.machine}.csv", index=False)
print("\n=== 2. COMPARAISONS APPARIÉES (différence moyenne [IC 95 %]) ===")
print(comp.to_string(index=False))

# =====================================================================
# 3. Règle de décision (fixée avant les résultats)
# =====================================================================
decisions = []
for (cle, strat), g in dfq.groupby(["modele", "strategie"], sort=False):
    rec = g.pivot(index="question_id", columns="variante", values="recall@5")
    mrr = g.pivot(index="question_id", columns="variante", values="mrr@10")
    meilleur = max(CANDIDATS, key=lambda c: rec[c].mean())
    restants, elimines = [], []
    for c in CANDIDATS:                       # étape 1 : couverture
        if c != meilleur and ic95((rec[c] - rec[meilleur]).to_numpy())[1] < 0:
            elimines.append(c)
        else:
            restants.append(c)
    choix = None
    for c in restants:                        # étape 2 : le plus simple non battu en MRR
        battu = any(ic95((mrr[d] - mrr[c]).to_numpy())[0] > 0
                    for d in restants if CANDIDATS.index(d) > CANDIDATS.index(c))
        if not battu:
            choix = c
            break
    decisions.append({"modele": cle, "strategie": strat, "meilleur_recall": meilleur,
                      "elimines_couverture": ",".join(elimines) or "-", "choix": choix})
dec = pd.DataFrame(decisions)
dec.to_csv(RES / f"choix_decision_{args.machine}.csv", index=False)
print("\n=== 3. DÉCISION PAR CONFIGURATION (règle fixée à l'avance) ===")
print(dec.to_string(index=False))
print("Stabilité du choix :", dec["choix"].value_counts().to_dict())

# =====================================================================
# 4. Questions françaises : les 6 variantes recalculées (indicatif)
# =====================================================================
tous = {k: v for k, v in cfg["embeddings"].items() if k.startswith("model_") and isinstance(v, dict)}
morceaux = []
for f in sorted(EVAL.glob("questions_*.csv")):
    d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    morceaux.append(d[d["question"].str.strip() != ""])
questions = pd.concat(morceaux, ignore_index=True)
sous_fr = questions[(questions["type"] != "hors_corpus") & (questions["question_fr"].str.strip() != "")].copy()
sous_fr["attendus"] = sous_fr["expected_doc_ids"].apply(lambda s: [x for x in s.split("|") if x])
ce = CrossEncoder(cfg["reranker"]["model"], device=DEVICE)


def jetons(texte):
    return re.findall(r"[a-z0-9£$]+", texte.lower())


def aggreger(ordre, doc_ids, n=10):
    vus, docs = set(), []
    for i in ordre:
        d = doc_ids[i]
        if d not in vus:
            vus.add(d)
            docs.append(d)
            if len(docs) >= n:
                break
    return docs


def metriques(docs, attendus):
    hits = [d in attendus for d in docs[:K]]
    recall = sum(hits) / len(attendus)
    rr = next((1 / i for i, d in enumerate(docs[:10], 1) if d in attendus), 0.0)
    return recall, rr


def rrf(ordres):
    cumul = {}
    for ordre in ordres:
        for rang, i in enumerate(ordre[:N_FUSION], 1):
            cumul[int(i)] = cumul.get(int(i), 0.0) + 1.0 / (K_RRF + rang)
    return [i for i, _ in sorted(cumul.items(), key=lambda x: (-x[1], x[0]))]


def reordonner(ordre, textes, question):
    tete = [int(i) for i in ordre[:N_RERANK]]
    scores = np.asarray(ce.predict([(question, textes[i]) for i in tete], show_progress_bar=False), dtype=float)
    return [i for _, i in sorted(zip(-scores, tete))] + [int(i) for i in ordre[N_RERANK:]]


lignes_fr = []
for cle in MODELES:
    m = tous[cle]
    modele = SentenceTransformer(m["name"], device=DEVICE)
    for strat in STRATEGIES:
        chunks = pd.read_csv(PROC / f"chunks_{strat}.csv")
        emb = np.load(EMB / f"{cle}__{strat}.npy")
        meta = json.loads((EMB / f"{cle}__{strat}.json").read_text(encoding="utf-8"))
        assert hashlib.sha256("\n".join(chunks["chunk_id"]).encode()).hexdigest() == meta["sha256_ordre_chunk_ids"]
        bm25 = BM25Okapi([jetons(t) for t in chunks["text"]])
        doc_ids, textes = chunks["doc_id"].to_numpy(), chunks["text"].tolist()
        for q in sous_fr.itertuples():
            texte_q = q.question_fr
            o_bm = np.argsort(-bm25.get_scores(jetons(texte_q)), kind="stable")
            qv = modele.encode([m.get("query_prefix", "") + texte_q], normalize_embeddings=True,
                               show_progress_bar=False, convert_to_numpy=True)[0].astype("float32")
            o_de = np.argsort(-(emb @ qv), kind="stable")
            o_rrf = rrf([o_bm, o_de])
            ordres = {"bm25": o_bm, "dense": o_de, "rrf": o_rrf,
                      "bm25_rerank": reordonner(o_bm, textes, texte_q),
                      "dense_rerank": reordonner(o_de, textes, texte_q),
                      "rrf_rerank": reordonner(o_rrf, textes, texte_q)}
            for var, o in ordres.items():
                r, rr = metriques(aggreger(o, doc_ids), q.attendus)
                lignes_fr.append({"modele": cle, "strategie": strat, "variante": var,
                                  "question_id": q.question_id, "recall_fr": r, "mrr_fr": rr})

fr = (pd.DataFrame(lignes_fr).groupby(["modele", "strategie", "variante"], sort=False)
        [["recall_fr", "mrr_fr"]].mean().round(3).reset_index())
fr.to_csv(RES / f"choix_francais_{args.machine}.csv", index=False)
print(f"\n=== 4. QUESTIONS FRANÇAISES (n={len(sous_fr)} : indicatif) ===")
print(fr.pivot_table(index=["modele", "strategie"], columns="variante", values="mrr_fr").round(3).to_string())

p = dec[(dec["modele"] == PRIMAIRE[0]) & (dec["strategie"] == PRIMAIRE[1])].iloc[0]
print(f"\n*** CHOIX POUR LA CONFIGURATION PRIMAIRE ({PRIMAIRE[0]} / {PRIMAIRE[1]}) : {p['choix']} ***")
print(f"\nFichiers écrits dans {RES}/ : choix_comparaisons, choix_decision, choix_francais (machine = {args.machine})")