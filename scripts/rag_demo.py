"""Étape 14b-c : démonstration du pipeline RAG complet (BM25 vs RRF+rerank, Qwen vs Llama).
Usage :
  python scripts/rag_demo.py --machine marouen                      # 6 questions du jeu de test
  python scripts/rag_demo.py --question "Who ..." --llm qwen2.5:3b-instruct --strategie bm25"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour importer src/
from src.rag import STRATEGIES, Recherche, appeler_ollama, hote_ollama, repondre  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--question", default=None, help="question libre (sinon : échantillon du jeu de test)")
parser.add_argument("--llm", default=None, help="un seul LLM (sinon : les deux de config.yaml)")
parser.add_argument("--strategie", default=None, choices=STRATEGIES)
parser.add_argument("--categorie", default=None, help="filtre optionnel : business, sport, ...")
args = parser.parse_args()

rech = Recherche()
cfg = rech.cfg
llms = [args.llm] if args.llm else [cfg["llm"]["model"], cfg["llm"]["model_alt"]]
strategies = [args.strategie] if args.strategie else STRATEGIES

# --- Vérification d'Ollama et des modèles installés ---
installes = [m["name"] for m in requests.get(f"{hote_ollama(cfg)}/api/tags", timeout=10).json()["models"]]
manquants = [m for m in llms if m not in installes]
if manquants:
    sys.exit(f"Modèle(s) absent(s) d'Ollama : {manquants}. Installés : {installes}")
print(f"Ollama : {hote_ollama(cfg)} | LLM : {llms} | stratégies : {strategies}")

# --- Questions : libre, ou échantillon déterministe (premières questions de chaque type) ---
if args.question:
    questions = pd.DataFrame([{"question_id": "LIBRE", "type": "libre", "question": args.question,
                               "expected_doc_ids": ""}])
else:
    morceaux = [pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
                for f in sorted(Path("data/eval").glob("questions_*.csv"))]
    q = pd.concat(morceaux, ignore_index=True).sort_values("question_id")
    q = q[q["question"].str.strip() != ""]
    quota = {"factuelle": 2, "multi_doc": 1, "ambigue": 1, "hors_corpus": 2}
    questions = pd.concat([q[q["type"] == t].head(n) for t, n in quota.items()], ignore_index=True)
print(f"Questions : {len(questions)} -> {len(questions) * len(llms) * len(strategies)} générations\n")

resultats = []
for llm in llms:  # boucle externe sur le LLM : évite de recharger les modèles en VRAM
    appeler_ollama([{"role": "user", "content": "Reply with OK."}], llm, cfg)  # échauffement (hors mesure)
    for strat in strategies:
        for r in questions.itertuples():
            res = repondre(r.question, rech, strat, llm, categorie=args.categorie)
            attendus = [d for d in r.expected_doc_ids.split("|") if d]
            res.update({"question_id": r.question_id, "type": r.type, "attendus": attendus,
                        "attendu_dans_contexte": any(p["doc_id"] in attendus for p in res["passages"]),
                        "attendu_cite": any(c in attendus for c in res["citations"])})
            resultats.append(res)
            print("=" * 90)
            print(f"{r.question_id} [{r.type}] | {llm} | {strat} | recherche {res['recherche_ms']} ms | "
                  f"génération {res['generation_ms']} ms ({res['tokens_reponse']} tokens)")
            print(f"Q : {r.question}")
            print(f"Contexte : {[p['doc_id'] for p in res['passages']]} | attendus : {attendus or '-'}")
            print(f"R : {res['reponse']}")
            print(f"-> refus={res['refus']} | citations={res['citations']} | "
                  f"hors contexte={res['citations_hors_contexte']} | sans citation={res['sans_citation']}")

# --- Sauvegarde (une ligne JSON par génération, passages inclus pour l'audit) ---
sortie = Path("results") / f"rag_demo_{args.machine}.jsonl"
with open(sortie, "w", encoding="utf-8") as f:
    for res in resultats:
        f.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")

# --- Synthèse (indicative : très peu de questions) ---
df = pd.DataFrame(resultats)
df["repondable"] = df["type"] != "hors_corpus"
lignes = []
for (llm, strat), g in df.groupby(["modele_llm", "strategie"], sort=False):
    rep, hc = g[g["repondable"]], g[~g["repondable"]]
    lignes.append({"llm": llm, "strategie": strat, "n": len(g),
                   "refus_corrects_hors_corpus": f"{int(hc['refus'].sum())}/{len(hc)}",
                   "refus_a_tort": f"{int(rep['refus'].sum())}/{len(rep)}",
                   "attendu_cite": f"{int(rep['attendu_cite'].sum())}/{len(rep)}",
                   "reponses_sans_citation": int(g["sans_citation"].sum()),
                   "citations_inventees": int(g["citations_hors_contexte"].str.len().sum()),
                   "generation_mediane_ms": round(float(g["generation_ms"].median()), 0)})
print("\n=== SYNTHÈSE (indicative) ===")
print(pd.DataFrame(lignes).to_string(index=False))
print(f"\nDétail complet : {sortie}")