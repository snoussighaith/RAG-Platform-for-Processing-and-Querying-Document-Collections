"""Étape 14a : index vectoriel FAISS persistant (exact, HNSW, par catégorie) et vérifications."""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import yaml
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
args = parser.parse_args()

# --- Configuration figée ---
CLE, STRAT, SEED = "model_b", "sent_150", 42
HNSW_M, EF_CONSTRUCTION, EF_SEARCH = 32, 200, 64   # valeurs usuelles, non optimisées
N_CHUNKS, K, N_REPET = 50, 5, 20                   # chunks récupérés, top-k, répétitions de latence
faiss.omp_set_num_threads(1)                       # un seul thread : construction et latence reproductibles

with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
torch.manual_seed(SEED)
DEVICE = cfg["embeddings"].get("device", "cpu")
m = cfg["embeddings"][CLE]
PROC, EVAL, RES = Path("data/processed"), Path("data/eval"), Path("results")
EMB, OUT = Path("indexes/embeddings"), Path("indexes/faiss")
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

# --- Données ---
chunks = pd.read_csv(PROC / f"chunks_{STRAT}.csv")
emb = np.load(EMB / f"{CLE}__{STRAT}.npy").astype("float32")
meta = json.loads((EMB / f"{CLE}__{STRAT}.json").read_text(encoding="utf-8"))
empreinte = hashlib.sha256("\n".join(chunks["chunk_id"]).encode()).hexdigest()
assert empreinte == meta["sha256_ordre_chunk_ids"], "vecteurs et chunks désalignés"
n, d = emb.shape
ids = np.arange(n, dtype="int64")          # identifiant FAISS = position du chunk dans chunks_sent_150.csv
doc_ids = chunks["doc_id"].to_numpy()
print(f"FAISS {faiss.__version__} | {m['name']} | {STRAT} | {n} vecteurs de dimension {d}")

# --- 1. Construction ---
temps = {}
t0 = time.perf_counter()
exact = faiss.IndexIDMap2(faiss.IndexFlatIP(d))
exact.add_with_ids(emb, ids)
temps["exact"] = time.perf_counter() - t0

t0 = time.perf_counter()
hnsw = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = EF_CONSTRUCTION
hnsw.add(emb)
hnsw.hnsw.efSearch = EF_SEARCH
temps["hnsw"] = time.perf_counter() - t0

par_cat = {}
for cat in sorted(chunks["category"].unique()):
    masque = (chunks["category"] == cat).to_numpy()
    idx = faiss.IndexIDMap2(faiss.IndexFlatIP(d))
    idx.add_with_ids(emb[masque], ids[masque])
    par_cat[cat] = idx

# --- 2. Sauvegarde ---
faiss.write_index(exact, str(OUT / "exact.faiss"))
faiss.write_index(hnsw, str(OUT / "hnsw.faiss"))
for cat, idx in par_cat.items():
    faiss.write_index(idx, str(OUT / f"cat_{cat}.faiss"))
chunks[["chunk_id", "doc_id", "category", "chunk_index", "start_word", "n_words"]].to_csv(
    OUT / "chunks_meta.csv", index=False)
(OUT / "index_meta.json").write_text(json.dumps({
    "modele": m["name"], "cle": CLE, "strategie": STRAT, "n_vecteurs": int(n), "dim": int(d),
    "metrique": "produit scalaire (vecteurs normalisés = cosinus)",
    "hnsw": {"M": HNSW_M, "efConstruction": EF_CONSTRUCTION, "efSearch": EF_SEARCH},
    "sha256_ordre_chunk_ids": empreinte, "faiss": faiss.__version__, "threads": 1,
}, indent=2, ensure_ascii=False), encoding="utf-8")

# --- 3. Rechargement depuis le disque ---
exact_r = faiss.read_index(str(OUT / "exact.faiss"))
hnsw_r = faiss.read_index(str(OUT / "hnsw.faiss"))   # read_index renvoie déjà un IndexHNSWFlathnsw_r.hnsw.efSearch = EF_SEARCH
cat_r = {cat: faiss.read_index(str(OUT / f"cat_{cat}.faiss")) for cat in par_cat}

# --- Questions (les 42 questions évaluées, pour comparer à l'étape 11c) ---
morceaux = []
for f in sorted(EVAL.glob("questions_*.csv")):
    dq = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    morceaux.append(dq[dq["question"].str.strip() != ""])
qs = pd.concat(morceaux, ignore_index=True)
qs = qs[qs["type"] != "hors_corpus"].reset_index(drop=True)
qs["attendus"] = qs["expected_doc_ids"].apply(lambda s: [x for x in s.split("|") if x])
cat_doc = dict(zip(chunks["doc_id"], chunks["category"]))
modele = SentenceTransformer(m["name"], device=DEVICE)
Q = modele.encode([m.get("query_prefix", "") + t for t in qs["question"]], normalize_embeddings=True,
                  show_progress_bar=False, convert_to_numpy=True).astype("float32")
print(f"Questions encodées : {len(Q)}")

# --- Vérification A : FAISS exact = produit matriciel ---
S, I = exact_r.search(Q, 10)
ref = -np.sort(-(Q @ emb.T), axis=1)[:, :10]
ecart = float(np.abs(S - ref).max())
assert ecart < 1e-4, f"FAISS exact diffère du produit matriciel ({ecart})"
S2, I2 = exact.search(Q, 10)
assert np.array_equal(I, I2), "l'index rechargé diffère de l'index en mémoire"
print(f"Vérification A : FAISS exact = produit matriciel (écart max {ecart:.1e}) ; rechargement identique : OK")


def aggreger(ids_chunks, n_docs=10):
    vus, docs = set(), []
    for i in ids_chunks:
        if i < 0:
            continue
        dd = doc_ids[i]
        if dd not in vus:
            vus.add(dd)
            docs.append(dd)
            if len(docs) >= n_docs:
                break
    return docs


def metriques(docs, attendus):
    hits = [x in attendus for x in docs[:K]]
    recall = sum(hits) / len(attendus)
    rr = next((1 / i for i, x in enumerate(docs[:10], 1) if x in attendus), 0.0)
    return recall, rr


def latence_ms(chercher):
    """Médiane sur les questions de la médiane de N_REPET recherches (après échauffement)."""
    chercher(0)
    par_question = []
    for i in range(len(Q)):
        mesures = []
        for _ in range(N_REPET):
            t0 = time.perf_counter()
            chercher(i)
            mesures.append(time.perf_counter() - t0)
        par_question.append(np.median(mesures))
    return float(np.median(par_question) * 1000)


systemes = {
    "numpy_produit_matriciel": lambda i: np.argsort(-(emb @ Q[i]), kind="stable")[:N_CHUNKS],
    "faiss_exact": lambda i: exact_r.search(Q[i:i + 1], N_CHUNKS)[1][0],
    "faiss_hnsw": lambda i: hnsw_r.search(Q[i:i + 1], N_CHUNKS)[1][0],
    "faiss_exact_filtre_categorie(oracle)":
        lambda i: cat_r[cat_doc[qs.loc[i, "attendus"][0]]].search(Q[i:i + 1], N_CHUNKS)[1][0],
}
_, I_exact = exact_r.search(Q, 10)
_, I_hnsw = hnsw_r.search(Q, 10)
recouvrement_hnsw = float(np.mean([len(set(I_hnsw[i]) & set(I_exact[i])) / 10 for i in range(len(Q))]))

taille = {"faiss_exact": (OUT / "exact.faiss").stat().st_size, "faiss_hnsw": (OUT / "hnsw.faiss").stat().st_size}
lignes = []
for nom, chercher in systemes.items():
    rec, rr = zip(*[metriques(aggreger(chercher(i)), qs.loc[i, "attendus"]) for i in range(len(Q))])
    lignes.append({
        "systeme": nom, "recall@5": round(float(np.mean(rec)), 3), "mrr@10": round(float(np.mean(rr)), 3),
        "latence_ms": round(latence_ms(chercher), 3),
        "construction_s": round(temps.get(nom.replace("faiss_", ""), float("nan")), 3) if nom in ("faiss_exact", "faiss_hnsw") else None,
        "taille_Mo": round(taille[nom] / 1e6, 2) if nom in taille else None,
    })
tab = pd.DataFrame(lignes)
tab.to_csv(RES / f"index_faiss_{args.machine}.csv", index=False)

print(f"\nVérification B : à comparer à l'étape 11c (BGE sent_150 : Recall@5 0.964, MRR@10 0.863)")
print(f"HNSW : part des 10 chunks de l'exact retrouvés (recouvrement@10) = {recouvrement_hnsw:.3f}")
print("\n=== INDEX : QUALITÉ, LATENCE (1 thread, recherche seule, sans encodage), TAILLE ===")
print(tab.to_string(index=False))
print(f"\nIndex sauvegardés dans {OUT}/ : {sorted(p.name for p in OUT.iterdir())}")