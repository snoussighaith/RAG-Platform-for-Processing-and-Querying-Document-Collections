"""Étape 13c : évaluation du jeu de confirmation (15 questions paraphrasées), configuration figée."""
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

# --- Configuration FIGÉE avant les résultats (identique à l'étape 12) ---
CLE, STRAT = "model_b", "sent_150"
K, K_RRF, N_FUSION, N_RERANK, SEED = 5, 60, 50, 20, 42
VARIANTES = ["bm25", "dense", "rrf", "bm25_rerank", "dense_rerank", "rrf_rerank"]
REF_42_DENSE_MOINS_BM25 = -0.059   # valeur mesurée sur les 42 questions (étape 11c)

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
torch.manual_seed(SEED)
DEVICE = cfg["embeddings"].get("device", "cpu")
PROC, EVAL, RES, EMB = Path("data/processed"), Path("data/eval"), Path("results"), Path("indexes/embeddings")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
m = cfg["embeddings"][CLE]
print(f"Configuration figée : {m['name']} | {STRAT} | k_RRF={K_RRF} | candidats={N_FUSION} | rerank={N_RERANK}")

q = pd.read_csv(EVAL / "confirmation.csv", sep=";", encoding="utf-8-sig", dtype=str).fillna("")
q["attendus"] = q["expected_doc_ids"].apply(lambda s: [x for x in s.split("|") if x])
print(f"Questions de confirmation : {len(q)}")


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
    dcg = sum(1 / np.log2(i + 1) for i, h in enumerate(hits, 1) if h)
    idcg = sum(1 / np.log2(i + 1) for i in range(1, min(len(attendus), K) + 1))
    return recall, rr, dcg / idcg


def ic95(valeurs):
    v = np.asarray(valeurs, dtype=float)
    rng = np.random.default_rng(SEED)
    moy = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return np.percentile(moy, [2.5, 97.5])


def rrf(ordres):
    cumul = {}
    for ordre in ordres:
        for rang, i in enumerate(ordre[:N_FUSION], 1):
            cumul[int(i)] = cumul.get(int(i), 0.0) + 1.0 / (K_RRF + rang)
    return [i for i, _ in sorted(cumul.items(), key=lambda x: (-x[1], x[0]))]


chunks = pd.read_csv(PROC / f"chunks_{STRAT}.csv")
emb = np.load(EMB / f"{CLE}__{STRAT}.npy")
meta = json.loads((EMB / f"{CLE}__{STRAT}.json").read_text(encoding="utf-8"))
assert hashlib.sha256("\n".join(chunks["chunk_id"]).encode()).hexdigest() == meta["sha256_ordre_chunk_ids"]
doc_ids, textes = chunks["doc_id"].to_numpy(), chunks["text"].tolist()
bm25 = BM25Okapi([jetons(t) for t in textes])
modele = SentenceTransformer(m["name"], device=DEVICE)
ce = CrossEncoder(cfg["reranker"]["model"], device=DEVICE)


def reordonner(ordre, question):
    tete = [int(i) for i in ordre[:N_RERANK]]
    scores = np.asarray(ce.predict([(question, textes[i]) for i in tete], show_progress_bar=False), dtype=float)
    return [i for _, i in sorted(zip(-scores, tete))] + [int(i) for i in ordre[N_RERANK:]]


lignes = []
for r in q.itertuples():
    o_bm = np.argsort(-bm25.get_scores(jetons(r.question)), kind="stable")
    qv = modele.encode([m.get("query_prefix", "") + r.question], normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)[0].astype("float32")
    o_de = np.argsort(-(emb @ qv), kind="stable")
    o_rrf = rrf([o_bm, o_de])
    ordres = {"bm25": o_bm, "dense": o_de, "rrf": o_rrf, "bm25_rerank": reordonner(o_bm, r.question),
              "dense_rerank": reordonner(o_de, r.question), "rrf_rerank": reordonner(o_rrf, r.question)}
    for var, o in ordres.items():
        docs = aggreger(o, doc_ids)
        rec, rr, nd = metriques(docs, r.attendus)
        lignes.append({"question_id": r.question_id, "variante": var, "recall@5": rec, "mrr@10": rr,
                       "ndcg@5": nd, "attendus": "|".join(r.attendus), "top5": "|".join(docs[:K])})
df = pd.DataFrame(lignes)
df.to_csv(RES / f"confirmation_questions_{args.machine}.csv", index=False)

# --- Résumé par variante ---
resume = []
for var in VARIANTES:
    g = df[df["variante"] == var]
    lo, hi = ic95(g["mrr@10"])
    resume.append({"variante": var, "n": len(g), "recall@5": round(g["recall@5"].mean(), 3),
                   "mrr@10": round(g["mrr@10"].mean(), 3), "mrr_ic95": f"[{lo:.2f};{hi:.2f}]",
                   "ndcg@5": round(g["ndcg@5"].mean(), 3), "echecs": int((g["recall@5"] == 0).sum())})
resume = pd.DataFrame(resume)
resume.to_csv(RES / f"confirmation_resume_{args.machine}.csv", index=False)
print("\n=== RÉSUMÉ (jeu de confirmation) ===")
print(resume.to_string(index=False))

# --- Comparaisons appariées contre BM25 ---
comp = []
for met in ["recall@5", "mrr@10", "ndcg@5"]:
    piv = df.pivot(index="question_id", columns="variante", values=met)
    for var in VARIANTES[1:]:
        d = (piv[var] - piv["bm25"]).to_numpy()
        lo, hi = ic95(d)
        comp.append({"metrique": met, "comparaison": f"{var} - bm25", "delta": round(d.mean(), 3),
                     "ic95": f"[{lo:+.2f};{hi:+.2f}]", "ic_contient_0": bool(lo <= 0 <= hi)})
comp = pd.DataFrame(comp)
comp.to_csv(RES / f"confirmation_comparaisons_{args.machine}.csv", index=False)
print("\n=== COMPARAISONS APPARIÉES CONTRE BM25 ===")
print(comp.to_string(index=False))

# --- Même configuration sur les 42 questions (rappel, étape 12) ---
chemin42 = RES / f"hybride_questions_{args.machine}.csv"
if chemin42.exists():
    h = pd.read_csv(chemin42)
    h = h[(h["modele"] == CLE) & (h["strategie"] == STRAT)]
    rappel = h.groupby("variante")[["recall@5", "mrr@10", "ndcg@5"]].mean().round(3).reindex(VARIANTES)
    print("\n=== RAPPEL : MÊME CONFIGURATION SUR LES 42 QUESTIONS ===")
    print(rappel.to_string())

# --- Verdict H7 ---
piv = df.pivot(index="question_id", columns="variante", values="mrr@10")
d_dense = (piv["dense"] - piv["bm25"]).to_numpy()
d_avance = (piv["rrf_rerank"] - piv["bm25"]).to_numpy()
lo_a, hi_a = ic95(d_avance)
print("\n=== VERDICT H7 (prédictions notées avant l'évaluation) ===")
print(f"(a) dense - bm25 (MRR) = {d_dense.mean():+.3f} contre {REF_42_DENSE_MOINS_BM25:+.3f} sur les 42 questions "
      f"-> {'conforme' if d_dense.mean() > REF_42_DENSE_MOINS_BM25 else 'non conforme'} (sens uniquement)")
print(f"(b) rrf_rerank - bm25 (MRR) = {d_avance.mean():+.3f} [{lo_a:+.2f};{hi_a:+.2f}] -> "
      f"{'positif' if d_avance.mean() > 0 else 'non positif'}"
      f"{', NON démontré (IC contient 0)' if lo_a <= 0 <= hi_a else ''}")
print(f"\nFichiers écrits dans {RES}/ : confirmation_questions, confirmation_resume, confirmation_comparaisons")