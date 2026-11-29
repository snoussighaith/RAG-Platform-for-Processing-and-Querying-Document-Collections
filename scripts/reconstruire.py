"""Reconstruction complète du projet en une commande, dans l'ordre des étapes.
Usage (PowerShell, à la racine du projet) :
  docker compose exec rag python scripts/reconstruire.py --machine marouen                 # index + recherche
  docker compose exec rag python scripts/reconstruire.py --machine marouen --niveau tout   # + génération (long)
Niveaux : index (corpus -> passages -> vecteurs -> index FAISS), recherche (+ évaluations du retrieval
et notebook), tout (+ génération, juge, latences : environ 1 h 30, nécessite Ollama et le GPU)."""
import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--niveau", default="recherche", choices=["index", "recherche", "tout"])
args = parser.parse_args()
M = ["--machine", args.machine]
PY = [sys.executable]

ETAPES = {
    "index": [
        ("Corpus nettoyé (doublons retirés)", PY + ["scripts/build_corpus.py"]),
        ("Découpage en passages (3 stratégies)", PY + ["scripts/chunk_corpus.py"]),
        ("Vecteurs des 4 modèles d'embeddings", PY + ["scripts/encoder_chunks.py"] + M),
        ("Index FAISS (exact, HNSW, par catégorie)", PY + ["scripts/construire_index.py"] + M),
    ],
    "recherche": [
        ("Baseline BM25", PY + ["scripts/baseline_bm25.py"] + M),
        ("Recherche dense (4 modèles)", PY + ["scripts/retrieval_dense.py"] + M),
        ("Hybride RRF et reranking (ablation)", PY + ["scripts/retrieval_hybride.py"] + M),
        ("Choix de la stratégie (règle fixée)", PY + ["scripts/choisir_retrieval.py"] + M),
        ("Jeu de confirmation", PY + ["scripts/evaluer_confirmation.py"] + M),
        ("Notebook de préparation (exécution)", ["jupyter", "nbconvert", "--to", "notebook", "--execute",
                                                 "--inplace", "notebooks/01_preparation_donnees.ipynb"]),
    ],
    "tout": [
        ("Génération des 260 réponses (reprise possible)", PY + ["scripts/generer_reponses.py"] + M),
        ("Juge LLM v1 (reprise possible)", PY + ["scripts/juger_reponses.py"] + M),
        ("Juge d'exactitude v2 (reprise possible)", PY + ["scripts/rejuger_exactitude.py"] + M),
        ("Évaluation de la génération (v1)", PY + ["scripts/evaluer_generation.py"] + M),
        ("Évaluation de la génération (v2)", PY + ["scripts/evaluer_generation.py"] + M + ["--version", "v2"]),
        ("Mesure contrôlée des latences", PY + ["scripts/mesurer_latences.py"] + M),
    ],
}
ordre = ["index", "recherche", "tout"]
a_faire = [e for niveau in ordre[:ordre.index(args.niveau) + 1] for e in ETAPES[niveau]]

# Données brutes : téléchargement Kaggle si absentes (jeton Kaggle dans .env)
raw = Path("data/raw")
if not (raw / "BBC News Train.csv").exists():
    print(">>> Données brutes absentes : téléchargement depuis Kaggle (learn-ai-bbc)")
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "competitions", "download", "-c", "learn-ai-bbc", "-p", str(raw)], check=True)
    with zipfile.ZipFile(raw / "learn-ai-bbc.zip") as z:
        z.extractall(raw)

debut = time.perf_counter()
for n, (titre, commande) in enumerate(a_faire, 1):
    print(f"\n{'=' * 90}\n[{n}/{len(a_faire)}] {titre}\n$ {' '.join(commande)}\n{'=' * 90}", flush=True)
    t0 = time.perf_counter()
    if subprocess.run(commande).returncode != 0:
        sys.exit(f"\nÉCHEC à l'étape {n} ({titre}). Corrige l'erreur ci-dessus puis relance : "
                 "les étapes longues reprennent là où elles s'étaient arrêtées.")
    print(f"--> terminé en {time.perf_counter() - t0:.0f} s", flush=True)
print(f"\nRECONSTRUCTION TERMINÉE ({args.niveau}) en {(time.perf_counter() - debut) / 60:.1f} min. "
      f"Résultats dans results/ (machine = {args.machine}).")
