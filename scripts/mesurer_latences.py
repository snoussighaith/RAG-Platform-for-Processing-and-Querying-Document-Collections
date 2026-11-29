"""Étape 17a : mesure PROPRE des latences et des ressources, étape par étape.
Protocole : GPU vérifié avant la mesure, échauffement exclu, 10 questions fixes (graine 42),
5 répétitions par mesure de recherche, médiane et 90e centile. Ne lance rien d'autre pendant la mesure."""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import (N_FUSION, N_RERANK, Recherche, appeler_ollama, construire_messages,  # noqa: E402
                     hote_ollama, jetons)

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--n_questions", type=int, default=10)
parser.add_argument("--repetitions", type=int, default=5)
args = parser.parse_args()
SEED = 42


def ram_mo():
    """Mémoire résidente du processus Python (Linux : /proc/self/status)."""
    try:
        for ligne in open("/proc/self/status"):
            if ligne.startswith("VmRSS"):
                return round(int(ligne.split()[1]) / 1024)
    except OSError:
        pass
    return None


def etat_gpu(hote):
    """Part du modèle chargée en VRAM pour chaque modèle en mémoire dans Ollama."""
    try:
        res = {}
        for m in requests.get(f"{hote}/api/ps", timeout=5).json().get("models", []):
            taille, vram = m.get("size") or 0, m.get("size_vram") or 0
            res[m.get("name")] = {"pct_gpu": round(100 * vram / taille) if taille else 0,
                                  "vram_mo": round(vram / 2**20)}
        return res
    except requests.exceptions.RequestException:
        return {}


def mesurer(fonction, repetitions):
    """Médiane (ms) de plusieurs exécutions d'une fonction."""
    durees = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        fonction()
        durees.append((time.perf_counter() - t0) * 1000)
    return float(np.median(durees))


ram_debut = ram_mo()
t0 = time.perf_counter()
rech = Recherche()
t_bm25_init = time.perf_counter() - t0
t0 = time.perf_counter()
rech._charger_dense()
t_dense_init = time.perf_counter() - t0
cfg, hote = rech.cfg, hote_ollama(rech.cfg)
print(f"Machine : {args.machine} | threads CPU visibles : {os.cpu_count()} | RAM du processus : "
      f"{ram_debut} -> {ram_mo()} Mo après chargement")
print(f"Chargement : BM25 + corpus {t_bm25_init:.1f} s | BGE + reranker + FAISS {t_dense_init:.1f} s")

# Questions fixes : répondables, tirées avec la graine 42
morceaux = [pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
            for f in sorted(Path("data/eval").glob("questions_*.csv"))]
q = pd.concat(morceaux)
q = q[(q["type"] != "hors_corpus") & (q["question"].str.strip() != "")].sort_values("question_id")
questions = random.Random(SEED).sample(q["question"].tolist(), min(args.n_questions, len(q)))

# Échauffement (exclu des mesures)
rech.rechercher(questions[0], "rrf_rerank")
for _ in range(2):
    rech.rechercher(questions[0], "bm25")

# --- 1. Recherche, étape par étape ---
lignes = []
for question in questions:
    qv_holder = {}

    def encoder():
        qv_holder["v"] = rech.modele.encode([rech.prefixe_q + question], normalize_embeddings=True,
                                            show_progress_bar=False, convert_to_numpy=True).astype("float32")

    encoder()
    ordre_bm25 = np.argsort(-rech.bm25.get_scores(jetons(question)), kind="stable")[:N_RERANK]
    paires = [(question, rech.textes[i]) for i in ordre_bm25]
    lignes.append({
        "bm25_scores_ms": mesurer(lambda: rech.bm25.get_scores(jetons(question)), args.repetitions),
        "encodage_question_ms": mesurer(encoder, args.repetitions),
        "faiss_exact_ms": mesurer(lambda: rech.index.search(qv_holder["v"], N_FUSION), args.repetitions),
        "rerank_20_passages_ms": mesurer(lambda: rech.reranker.predict(paires, show_progress_bar=False),
                                         args.repetitions),
        "total_bm25_ms": mesurer(lambda: rech.rechercher(question, "bm25"), args.repetitions),
        "total_rrf_rerank_ms": mesurer(lambda: rech.rechercher(question, "rrf_rerank"), args.repetitions),
    })
rec = pd.DataFrame(lignes)
resume = pd.DataFrame({"mediane_ms": rec.median().round(2), "p90_ms": rec.quantile(0.9).round(2)})
print(f"\n=== 1. RECHERCHE ({len(questions)} questions x {args.repetitions} répétitions, CPU) ===")
print(resume.to_string())

# --- 2. Génération : chaque LLM, GPU vérifié juste avant ---
gen = []
for llm in [cfg["llm"]["model"], cfg["llm"]["model_alt"]]:
    appeler_ollama([{"role": "user", "content": "Reply with OK."}], llm, cfg)   # chargement + échauffement
    gpu = etat_gpu(hote).get(llm, {})
    print(f"\n{llm} : {gpu.get('pct_gpu', '?')} % sur GPU | VRAM {gpu.get('vram_mo', '?')} Mo")
    for question in questions:
        passages = rech.rechercher(question, "bm25")
        r = appeler_ollama(construire_messages(question, passages), llm, cfg)
        debit = r["tokens_reponse"] / (r["duree_eval_ms"] / 1000) if r["duree_eval_ms"] else None
        gen.append({"llm": llm, "pct_gpu": gpu.get("pct_gpu"), "vram_mo": gpu.get("vram_mo"),
                    "generation_ms": r["generation_ms"], "chargement_ms": r["chargement_ms"],
                    "tokens_prompt": r["tokens_prompt"], "tokens_reponse": r["tokens_reponse"],
                    "tokens_par_s": round(debit, 1) if debit else None})
gen = pd.DataFrame(gen)
synth = gen.groupby("llm").agg(pct_gpu=("pct_gpu", "first"), vram_mo=("vram_mo", "first"),
                               generation_mediane_s=("generation_ms", lambda s: round(s.median() / 1000, 2)),
                               generation_p90_s=("generation_ms", lambda s: round(s.quantile(0.9) / 1000, 2)),
                               tokens_par_s_median=("tokens_par_s", "median"),
                               tokens_prompt_median=("tokens_prompt", "median"),
                               chargement_max_ms=("chargement_ms", "max"))
print(f"\n=== 2. GÉNÉRATION ({len(questions)} questions par LLM, contexte BM25) ===")
print(synth.to_string())
if (gen["pct_gpu"].fillna(0) == 0).any():
    print("ATTENTION : un LLM tourne sans GPU pendant la mesure -> docker compose restart ollama, puis relancer.")

Path("results").mkdir(exist_ok=True)
rec.to_csv(f"results/latences_recherche_{args.machine}.csv", index=False)
gen.to_csv(f"results/latences_generation_{args.machine}.csv", index=False)
resume.to_csv(f"results/latences_resume_recherche_{args.machine}.csv")
synth.to_csv(f"results/latences_resume_generation_{args.machine}.csv")
print(f"\nRAM du processus en fin de mesure : {ram_mo()} Mo | fichiers : results/latences_*_{args.machine}.csv")