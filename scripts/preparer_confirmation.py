"""Étape 13b : prépare le jeu de CONFIRMATION (15 questions paraphrasées) sur des articles jamais utilisés."""
import argparse
import random
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--force", action="store_true", help="écrase le gabarit existant")
args = parser.parse_args()

PROC, EVAL = Path("data/processed"), Path("data/eval")
corpus = pd.read_csv(PROC / "corpus.csv").set_index("doc_id")

# Articles déjà utilisés par les questions existantes : à exclure
utilises = set()
for f in sorted(EVAL.glob("questions_*.csv")):
    d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    for s in d["expected_doc_ids"]:
        utilises.update(x for x in s.split("|") if x)
print(f"Articles déjà utilisés par les questions existantes : {len(utilises)}")

# Tirage reproductible (graine 42) : 3 articles libres par catégorie
rng = random.Random(42)
lignes = []
for cat in sorted(corpus["category"].unique()):
    libres = sorted(d for d in corpus.index[corpus["category"] == cat] if d not in utilises)
    rng.shuffle(libres)
    for d in libres[:3]:
        lignes.append({
            "question_id": f"C{len(lignes) + 1:02d}", "auteur": "", "type": "paraphrase",
            "question": "", "expected_doc_ids": d, "reference_answer": "", "notes": "",
        })
assert len(lignes) == 15 and not (set(l["expected_doc_ids"] for l in lignes) & utilises)

chemin = EVAL / "confirmation.csv"
if chemin.exists() and not args.force:
    print(f"ATTENTION : {chemin} existe déjà : NON écrasé (ton travail est protégé).")
else:
    pd.DataFrame(lignes).to_csv(chemin, sep=";", index=False, encoding="utf-8-sig")
    print(f"Gabarit écrit : {chemin} (15 lignes)")

# Feuille de travail locale (non versionnée) : les 15 articles à lire
sortie = PROC / "feuille_confirmation.txt"
with open(sortie, "w", encoding="utf-8") as f:
    for l in lignes:
        r = corpus.loc[l["expected_doc_ids"]]
        f.write("=" * 80 + "\n")
        f.write(f"{l['question_id']} | {l['expected_doc_ids']} | {r['category']} | {r['n_words']} mots\n{r['text']}\n\n")
print(f"Feuille de travail : {sortie}")
print("Catégories :", pd.Series([corpus.loc[l['expected_doc_ids'], 'category'] for l in lignes]).value_counts().to_dict())