"""Étape 15b : juge LLM. Pour chaque réponse générée (étape 15a), deux jugements séparés :
  - EXACTITUDE : la réponse contient-elle les faits de la réponse de référence ?
  - FIDÉLITÉ   : chaque affirmation est-elle soutenue par les passages fournis au LLM ?
Reprise possible : les jugements déjà enregistrés sont sautés."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import construire_contexte, hote_ollama  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
parser.add_argument("--juge", default=None, help="modèle juge (défaut : llm.model de config.yaml)")
args = parser.parse_args()

import yaml  # noqa: E402
with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
JUGE = args.juge or cfg["llm"]["model"]
HOTE = hote_ollama(cfg)

PROMPT_EXACTITUDE = """You are a strict grader. Compare a CANDIDATE answer with a REFERENCE answer to the same question.
The reference answer may be written in French and may use a decimal comma (1,35 = 1.35): compare the facts, not the language or the wording.
Ignore identifiers in square brackets such as [bbc_123].
Labels:
- "correct": the candidate contains all key facts of the reference and nothing that contradicts it.
- "partial": some key facts are correct, but at least one key fact is missing.
- "incorrect": a key fact is wrong or contradicts the reference, or the key facts are absent.
Reply ONLY with JSON: {"label": "correct" | "partial" | "incorrect", "reason": "<one short sentence>"}"""

PROMPT_FIDELITE = """You check whether an ANSWER is supported by the SOURCE PASSAGES.
Use ONLY the passages, never your own knowledge. Ignore style; judge factual claims only.
Labels:
- "supported": every factual claim of the answer is stated in the passages.
- "partially_supported": some claims are stated in the passages, but at least one claim is not.
- "not_supported": the main claim of the answer is not stated in the passages.
Reply ONLY with JSON: {"label": "supported" | "partially_supported" | "not_supported", "reason": "<one short sentence>"}"""

LABELS = {"exactitude": {"correct", "partial", "incorrect"},
          "fidelite": {"supported", "partially_supported", "not_supported"}}


def juger(systeme, utilisateur, attendus):
    """Appel au juge en mode JSON (température 0) ; 1 nouvel essai si la sortie est invalide."""
    for essai in range(2):
        r = requests.post(f"{HOTE}/api/chat", timeout=300, json={
            "model": JUGE, "stream": False, "format": "json", "keep_alive": "10m",
            "options": {"temperature": 0.0, "seed": 42 + essai, "num_ctx": 4096},
            "messages": [{"role": "system", "content": systeme}, {"role": "user", "content": utilisateur}]})
        r.raise_for_status()
        texte = r.json()["message"]["content"]
        try:
            d = json.loads(texte)
            label = str(d.get("label", "")).strip().lower()
            raison = str(d.get("reason", ""))[:300]
        except json.JSONDecodeError:
            m = re.search(r'"label"\s*:\s*"([a-z_]+)"', texte)
            label, raison = (m.group(1) if m else ""), texte[:300]
        if label in attendus:
            return label, raison
    return "erreur_juge", texte[:300]


entree = Path("results") / f"generations_{args.machine}.jsonl"
sortie = Path("results") / f"jugements_{args.machine}.jsonl"
generations = [json.loads(l) for l in open(entree, encoding="utf-8")]
faits = set()
if sortie.exists():
    faits = {(j["question_id"], j["modele_llm"], j["strategie"])
             for j in map(json.loads, open(sortie, encoding="utf-8"))}
print(f"Juge : {JUGE} | générations : {len(generations)} | déjà jugées : {len(faits)} | sortie : {sortie}")

with open(sortie, "a", encoding="utf-8") as f:
    for n, g in enumerate(generations, 1):
        cle = (g["question_id"], g["modele_llm"], g["strategie"])
        if cle in faits:
            continue
        t0 = time.perf_counter()
        j = {"question_id": g["question_id"], "modele_llm": g["modele_llm"], "strategie": g["strategie"],
             "jeu": g["jeu"], "type": g["type"], "refus": g["refus"], "juge": JUGE}
        hors_corpus = g["type"] == "hors_corpus"
        # Exactitude : règle déterministe pour les refus et les questions hors corpus
        if g["refus"]:
            j["exactitude"], j["raison_exactitude"] = ("correct", "refus attendu") if hors_corpus \
                else ("refus", "refus d'une question répondable")
        elif hors_corpus:
            j["exactitude"], j["raison_exactitude"] = "incorrect", "a répondu au lieu de refuser"
        else:
            j["exactitude"], j["raison_exactitude"] = juger(
                PROMPT_EXACTITUDE,
                f"QUESTION: {g['question']}\nREFERENCE: {g['reference_answer']}\nCANDIDATE: {g['reponse']}",
                LABELS["exactitude"])
        # Fidélité : jugée pour toute réponse qui n'est pas un refus (y compris hors corpus)
        if g["refus"]:
            j["fidelite"], j["raison_fidelite"] = "na", "refus"
        else:
            j["fidelite"], j["raison_fidelite"] = juger(
                PROMPT_FIDELITE,
                f"SOURCE PASSAGES:\n{construire_contexte(g['passages'])}\n\nANSWER: {g['reponse']}",
                LABELS["fidelite"])
        j["juge_ms"] = round((time.perf_counter() - t0) * 1000)
        f.write(json.dumps(j, ensure_ascii=False) + "\n")
        f.flush()
        print(f"[{n}/{len(generations)}] {cle[0]:4s} {cle[1]:20s} {cle[2]:10s} "
              f"exactitude={j['exactitude']:10s} fidelite={j['fidelite']}")

jugements = [json.loads(l) for l in open(sortie, encoding="utf-8")]
erreurs = sum(j["exactitude"] == "erreur_juge" or j["fidelite"] == "erreur_juge" for j in jugements)
print(f"\nJugements : {len(jugements)} | sorties invalides du juge (erreur_juge) : {erreurs}")