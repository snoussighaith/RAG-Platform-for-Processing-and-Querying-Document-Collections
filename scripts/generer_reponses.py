"""Étape 15a : génère les réponses RAG pour TOUTES les questions (jeu principal + confirmation),
2 stratégies x 2 LLM. Reprise possible : les générations déjà enregistrées sont sautées."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import STRATEGIES, Recherche, appeler_ollama, repondre  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--llm", nargs="+", default=None, help="LLM à exécuter (défaut : les deux)")
args = parser.parse_args()

rech = Recherche()
cfg = rech.cfg
llms = args.llm or [cfg["llm"]["model"], cfg["llm"]["model_alt"]]

# --- Toutes les questions : jeu principal (A, B) + jeu de confirmation (C) ---
morceaux = []
for f in sorted(Path("data/eval").glob("questions_*.csv")) + [Path("data/eval/confirmation.csv")]:
    if f.exists():
        d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
        d["jeu"] = "confirmation" if f.name == "confirmation.csv" else "principal"
        morceaux.append(d[d["question"].str.strip() != ""])
questions = pd.concat(morceaux, ignore_index=True)
print(f"Questions : {len(questions)} ({questions['jeu'].value_counts().to_dict()}) | "
      f"types : {questions['type'].value_counts().to_dict()}")

sortie = Path("results") / f"generations_{args.machine}.jsonl"
faites = set()
if sortie.exists():
    with open(sortie, encoding="utf-8") as f:
        for ligne in f:
            r = json.loads(ligne)
            faites.add((r["question_id"], r["modele_llm"], r["strategie"]))
total = len(questions) * len(llms) * len(STRATEGIES)
print(f"Générations : {total} au total | déjà faites : {len(faites)} | fichier : {sortie}")

# Échauffement des modèles de recherche (hors mesure) : le 1er appel charge BGE et le reranker
# Échauffement des modèles de recherche (hors mesure), seulement s'il reste des générations
if len(faites) < total:
    rech.rechercher("warm up", "rrf_rerank")
n = 0
with open(sortie, "a", encoding="utf-8") as f:
    for llm in llms:  # boucle externe sur le LLM : un seul chargement en VRAM par modèle
        appeler_ollama([{"role": "user", "content": "Reply with OK."}], llm, cfg)  # échauffement
        for strat in STRATEGIES:
            for q in questions.itertuples():
                if (q.question_id, llm, strat) in faites:
                    continue
                res = repondre(q.question, rech, strat, llm)
                attendus = [d for d in q.expected_doc_ids.split("|") if d]
                res.update({"question_id": q.question_id, "jeu": q.jeu, "type": q.type,
                            "attendus": attendus, "reference_answer": q.reference_answer,
                            "attendu_dans_contexte": any(p["doc_id"] in attendus for p in res["passages"]),
                            "attendu_cite": any(c in attendus for c in res["citations"])})
                f.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                f.flush()  # écrit immédiatement : une interruption ne perd rien
                n += 1
                print(f"[{len(faites) + n}/{total}] {q.question_id:4s} {llm:20s} {strat:10s} "
                      f"gen {res['generation_ms']:7.0f} ms | refus={res['refus']} reserve={res['reserve']} "
                      f"cit={res['citations']}")

# --- Synthèse automatique (avant jugement de fidélité) ---
df = pd.read_json(sortie, lines=True)
df["repondable"] = df["type"] != "hors_corpus"
lignes = []
for (jeu, llm, strat), g in df.groupby(["jeu", "modele_llm", "strategie"], sort=False):
    rep, hc = g[g["repondable"]], g[~g["repondable"]]
    lignes.append({"jeu": jeu, "llm": llm, "strategie": strat, "n": len(g),
                   "refus_hors_corpus": f"{int(hc['refus'].sum())}/{len(hc)}",
                   "refus_a_tort": f"{int(rep['refus'].sum())}/{len(rep)}",
                   "avec_reserve": int(g["reserve"].sum()),
                   "attendu_dans_contexte": f"{int(rep['attendu_dans_contexte'].sum())}/{len(rep)}",
                   "attendu_cite": f"{int(rep['attendu_cite'].sum())}/{len(rep)}",
                   "sans_citation": int(g["sans_citation"].sum()),
                   "citations_inventees": int(g["citations_hors_contexte"].str.len().sum()),
                   "citation_sur_refus": int(g["citation_sur_refus"].sum()),
                   "gen_mediane_ms": round(float(g["generation_ms"].median())),
                   "recherche_mediane_ms": round(float(g["recherche_ms"].median()))})
tab = pd.DataFrame(lignes)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
tab.to_csv(Path("results") / f"generations_resume_{args.machine}.csv", index=False)
print("\n=== SYNTHÈSE AUTOMATIQUE (format et refus ; la fidélité sera jugée à l'étape 15b) ===")
print(tab.to_string(index=False))