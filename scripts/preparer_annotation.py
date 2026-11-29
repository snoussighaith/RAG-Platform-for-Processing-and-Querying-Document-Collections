"""Étape 15b : tire un échantillon stratifié de réponses à annoter À LA MAIN, à l'aveugle
(sans le LLM, la stratégie ni le verdict du juge), pour mesurer ensuite l'accord juge/humain."""
import argparse
import json
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--par_groupe", type=int, default=10, help="réponses par couple LLM x stratégie")
parser.add_argument("--force", action="store_true", help="écrase une feuille existante (perd les annotations)")
args = parser.parse_args()

feuille = Path("data/processed") / f"annotation_feuille_{args.machine}.csv"   # textes : non versionnée
cles = Path("results") / f"annotation_cles_{args.machine}.csv"                # correspondances : versionnée
if feuille.exists() and not args.force:
    raise SystemExit(f"{feuille} existe déjà : NON écrasée (tes annotations sont protégées).")

g = pd.DataFrame([json.loads(l) for l in open(Path("results") / f"generations_{args.machine}.jsonl",
                                              encoding="utf-8")])
g = g[g["type"] != "hors_corpus"]  # les hors corpus sont jugés par une règle, pas par le juge
ech = g.groupby(["modele_llm", "strategie"]).sample(n=args.par_groupe, random_state=42)  # tirage stratifié
ech = ech.sample(frac=1, random_state=42).reset_index(drop=True)   # mélange : l'annotateur ne voit pas les groupes
ech["id_eval"] = [f"E{i + 1:03d}" for i in range(len(ech))]


def passages(ps):
    return "\n\n".join(f"[{p['doc_id']}] {p['texte']}" for p in ps)


pd.DataFrame({
    "id_eval": ech["id_eval"], "question": ech["question"], "reference_answer": ech["reference_answer"],
    "reponse": ech["reponse"], "passages": ech["passages"].apply(passages),
    "humain_exactitude": "", "humain_fidelite": "", "commentaire": "",
}).to_csv(feuille, sep=";", index=False, encoding="utf-8-sig")
ech[["id_eval", "question_id", "modele_llm", "strategie", "jeu", "type", "refus"]].to_csv(cles, index=False)
print(f"Échantillon : {len(ech)} réponses | répartition :")
print(ech.groupby(["modele_llm", "strategie"]).size().to_string())
print(f"Refus dans l'échantillon : {int(ech['refus'].sum())}")
print(f"Feuille à annoter (non versionnée) : {feuille}")
print(f"Correspondances (versionnées)      : {cles}")