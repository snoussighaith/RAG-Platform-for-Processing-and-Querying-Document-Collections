"""Étape 15d : diagnostic des désaccords juge / référence sur l'échantillon de 40 réponses.
Hypothèse testée : le juge se trompe davantage quand la réponse de référence est en français."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
args = parser.parse_args()
RES = Path("results")
cles = ["question_id", "modele_llm", "strategie"]

gen = pd.DataFrame([json.loads(l) for l in open(RES / f"generations_{args.machine}.jsonl", encoding="utf-8")])
jug = pd.DataFrame([json.loads(l) for l in open(RES / f"jugements_{args.machine}.jsonl", encoding="utf-8")])
ech = pd.read_csv(RES / f"annotation_cles_{args.machine}.csv")
ref = pd.read_csv(RES / f"annotation_{args.machine}.csv", encoding="utf-8-sig")
d = (ech.merge(ref, on="id_eval")
        .merge(jug[cles + ["exactitude", "fidelite", "raison_exactitude", "raison_fidelite"]], on=cles)
        .merge(gen[cles + ["question", "reference_answer", "reponse"]], on=cles))

MOTS_FR = r"\b(le|la|les|des|du|est|une|avec|pour|dans|qui|été|avait|aux)\b|[éèêàùç]"
d["reference_fr"] = d["reference_answer"].str.lower().str.count(MOTS_FR) >= 2
d["desaccord_exactitude"] = d["claude_exactitude"] != d["exactitude"]
d["desaccord_fidelite"] = d["claude_fidelite"] != d["fidelite"]

print("=== DÉSACCORDS SUR L'EXACTITUDE SELON LA LANGUE DE LA RÉFÉRENCE ===")
t = d.groupby("reference_fr").agg(n=("id_eval", "size"), desaccords=("desaccord_exactitude", "sum"),
                                  juge_incorrect=("exactitude", lambda s: int((s == "incorrect").sum())))
t.index = t.index.map({True: "référence en français", False: "référence en anglais"})
print(t.to_string())

print("\n=== TYPES DE DÉSACCORDS (référence -> juge) ===")
print(d[d["desaccord_exactitude"]].groupby(["claude_exactitude", "exactitude"]).size().to_string())
print(d[d["desaccord_fidelite"]].groupby(["claude_fidelite", "fidelite"]).size().to_string())


def court(s, n=160):
    s = re.sub(r"\s+", " ", str(s))
    return s if len(s) <= n else s[:n] + "..."


print("\n=== DÉTAIL DES DÉSACCORDS ===")
for r in d[d["desaccord_exactitude"] | d["desaccord_fidelite"]].itertuples():
    print("-" * 100)
    print(f"{r.id_eval} {r.question_id} | {r.modele_llm} / {r.strategie} | référence FR : {r.reference_fr}")
    print(f"  REF  : {court(r.reference_answer)}")
    print(f"  REP  : {court(r.reponse)}")
    if r.desaccord_exactitude:
        print(f"  EXACTITUDE référence={r.claude_exactitude} juge={r.exactitude} | raison du juge : "
              f"{court(r.raison_exactitude, 200)}")
    if r.desaccord_fidelite:
        print(f"  FIDÉLITÉ   référence={r.claude_fidelite} juge={r.fidelite} | raison du juge : "
              f"{court(r.raison_fidelite, 200)}")

# Ampleur sur les 260 jugements : part de références en français parmi les questions répondables
g = jug.merge(gen[cles + ["reference_answer"]], on=cles)
g = g[g["type"] != "hors_corpus"]
g["reference_fr"] = g["reference_answer"].str.lower().str.count(MOTS_FR) >= 2
print("\n=== SUR LES 228 RÉPONSES RÉPONDABLES : TAUX 'incorrect' DU JUGE SELON LA LANGUE DE LA RÉFÉRENCE ===")
print(g.groupby("reference_fr").agg(n=("question_id", "size"),
                                    taux_incorrect=("exactitude", lambda s: round((s == "incorrect").mean(), 3)))
       .rename(index={True: "référence en français", False: "référence en anglais"}).to_string())