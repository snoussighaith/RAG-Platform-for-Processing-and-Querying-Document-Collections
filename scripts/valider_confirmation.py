"""Valide le jeu de confirmation et mesure son recouvrement lexical avec les articles,
comparé à celui des questions existantes (preuve chiffrée que les questions sont paraphrasées)."""
import re
import sys
from pathlib import Path

import pandas as pd

EVAL, PROC = Path("data/eval"), Path("data/processed")
corpus = pd.read_csv(PROC / "corpus.csv").set_index("doc_id")

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being has have
had do does did what which who whom whose when where why how that this these those it its as into than
then there their they he she his her him them we you your i not no after before over under about against
between during while will would can could should may might also more most some any each other such""".split())


def jetons(texte):
    return re.findall(r"[a-z0-9£$]+", texte.lower())


def contenu(texte):
    return [t for t in jetons(texte) if t not in STOP and len(t) > 1]


def recouvrement(question, docs):
    """Part des mots porteurs de sens de la question qui figurent dans les articles attendus."""
    mots = contenu(question)
    if not mots:
        return float("nan")
    texte = set()
    for d in docs:
        texte |= set(jetons(corpus.loc[d, "text"]))
    return sum(m in texte for m in mots) / len(mots)


def ngrammes(j, n):
    return {" ".join(j[i:i + n]) for i in range(len(j) - n + 1)}


# --- Référence : les questions existantes (hors_corpus exclues) ---
ref, utilises = [], set()
for f in sorted(EVAL.glob("questions_*.csv")):
    d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    for r in d.itertuples():
        docs = [x for x in r.expected_doc_ids.split("|") if x]
        utilises.update(docs)
        if docs and r.question.strip():
            ref.append(recouvrement(r.question, docs))
ref = pd.Series(ref)

# --- Jeu de confirmation ---
df = pd.read_csv(EVAL / "confirmation.csv", sep=";", encoding="utf-8-sig", dtype=str).fillna("")
erreurs, avertissements, rec = [], [], []
if len(df) != 15:
    erreurs.append(f"{len(df)} lignes au lieu de 15")
if not df["question_id"].is_unique:
    erreurs.append("question_id en double")
for r in df.itertuples():
    docs = [x for x in r.expected_doc_ids.split("|") if x]
    if not r.question.strip():
        erreurs.append(f"{r.question_id} : question vide")
        continue
    if not r.reference_answer.strip():
        erreurs.append(f"{r.question_id} : réponse de référence vide")
    for d in docs:
        if d not in corpus.index:
            erreurs.append(f"{r.question_id} : doc_id inconnu {d}")
    valides = [d for d in docs if d in corpus.index]
    rec.append(recouvrement(r.question, valides))
    if any(ngrammes(jetons(r.question), 6) & ngrammes(jetons(corpus.loc[d, "text"]), 6) for d in valides):
        avertissements.append(f"{r.question_id} : 6 mots consécutifs identiques au texte (reformule)")
    if docs and docs[0] in utilises:
        avertissements.append(f"{r.question_id} : {docs[0]} est déjà utilisé par une question existante")

rec = pd.Series(rec)
print(f"Questions renseignées : {len(rec)} / 15")
print("Recouvrement lexical question -> article (part des mots porteurs de sens présents dans l'article) :")
print(f"  questions existantes (n={len(ref)}) : moyenne {ref.mean():.2f} | médiane {ref.median():.2f}")
if len(rec):
    print(f"  jeu de confirmation  (n={len(rec)}) : moyenne {rec.mean():.2f} | médiane {rec.median():.2f}")
    if rec.mean() >= ref.mean():
        avertissements.append("le recouvrement n'est pas plus faible que celui des questions existantes : "
                              "les questions ne sont pas plus paraphrasées")
for e in erreurs:
    print("ERREUR       :", e)
for a in avertissements:
    print("AVERTISSEMENT:", a)
print("RÉSULTAT :", "OK" if not erreurs else f"{len(erreurs)} erreur(s) à corriger")
sys.exit(1 if erreurs else 0)