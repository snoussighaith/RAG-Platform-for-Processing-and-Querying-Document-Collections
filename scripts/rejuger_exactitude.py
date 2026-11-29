"""Étape 15e : nouveau jugement de l'EXACTITUDE avec un prompt v2 (une seule révision, déclarée
à l'avance). Corrige le défaut diagnostiqué en 15d : le juge v1 pénalisait les informations
supplémentaires et les identifiants [bbc_...]. La fidélité v1 est conservée telle quelle.
Sortie : results/jugements_v2_<machine>.jsonl (le fichier v1 n'est pas modifié). Reprise possible."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import hote_ollama  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
args = parser.parse_args()
with open("config.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
JUGE, HOTE = cfg["llm"]["model"], hote_ollama(cfg)

PROMPT_EXACTITUDE_V2 = """You are a grader. Decide whether the CANDIDATE answer gives the key facts of the REFERENCE answer to the QUESTION.
The reference may be written in French and may use a decimal comma (1,35 = 1.35): compare facts, not language or wording.
Important rules:
- Extra details in the candidate that are not in the reference must NOT lower the label, unless they directly contradict a key fact of the reference.
- Only the facts that answer the QUESTION are key facts; details of the reference that the question does not ask for are optional.
Labels:
- "correct": the candidate states every key fact that answers the question, and none is contradicted.
- "partial": the candidate states some key facts, but at least one key fact asked by the question is missing.
- "incorrect": a key fact is wrong or contradicted, or no key fact is present.
First list the key facts, then decide. Reply ONLY with JSON:
{"key_facts": ["..."], "missing": ["..."], "contradicted": ["..."], "label": "correct" | "partial" | "incorrect"}"""
LABELS = {"correct", "partial", "incorrect"}


def juger(utilisateur):
    for essai in range(2):
        r = requests.post(f"{HOTE}/api/chat", timeout=300, json={
            "model": JUGE, "stream": False, "format": "json", "keep_alive": "10m",
            "options": {"temperature": 0.0, "seed": 42 + essai, "num_ctx": 4096},
            "messages": [{"role": "system", "content": PROMPT_EXACTITUDE_V2},
                         {"role": "user", "content": utilisateur}]})
        r.raise_for_status()
        texte = r.json()["message"]["content"]
        try:
            d = json.loads(texte)
            label = str(d.get("label", "")).strip().lower()
            raison = json.dumps({k: d.get(k) for k in ("missing", "contradicted")}, ensure_ascii=False)[:300]
        except json.JSONDecodeError:
            m = re.search(r'"label"\s*:\s*"([a-z_]+)"', texte)
            label, raison = (m.group(1) if m else ""), texte[:300]
        if label in LABELS:
            return label, raison
    return "erreur_juge", texte[:300]


RES = Path("results")
gen = {(g["question_id"], g["modele_llm"], g["strategie"]): g
       for g in map(json.loads, open(RES / f"generations_{args.machine}.jsonl", encoding="utf-8"))}
v1 = [json.loads(l) for l in open(RES / f"jugements_{args.machine}.jsonl", encoding="utf-8")]
sortie = RES / f"jugements_v2_{args.machine}.jsonl"
faits = set()
if sortie.exists():
    faits = {(j["question_id"], j["modele_llm"], j["strategie"]) for j in map(json.loads, open(sortie, encoding="utf-8"))}
print(f"Juge : {JUGE} | prompt d'exactitude v2 | jugements v1 : {len(v1)} | déjà faits en v2 : {len(faits)}")

with open(sortie, "a", encoding="utf-8") as f:
    for n, j in enumerate(v1, 1):
        cle = (j["question_id"], j["modele_llm"], j["strategie"])
        if cle in faits:
            continue
        j = dict(j)
        j["exactitude_v1"] = j["exactitude"]
        g = gen[cle]
        # Les refus et les questions hors corpus gardent la règle déterministe de la v1
        if not g["refus"] and g["type"] != "hors_corpus":
            t0 = time.perf_counter()
            candidat = re.sub(r"\[[^\]]*\]", "", g["reponse"]).strip()   # identifiants retirés avant jugement
            j["exactitude"], j["raison_exactitude"] = juger(
                f"QUESTION: {g['question']}\nREFERENCE: {g['reference_answer']}\nCANDIDATE: {candidat}")
            j["juge_ms"] = round((time.perf_counter() - t0) * 1000)
            print(f"[{n}/{len(v1)}] {cle[0]:4s} {cle[1]:20s} {cle[2]:10s} v1={j['exactitude_v1']:10s} v2={j['exactitude']}")
        j["version_prompt"] = "v2"
        f.write(json.dumps(j, ensure_ascii=False) + "\n")
        f.flush()

v2 = [json.loads(l) for l in open(sortie, encoding="utf-8")]
print(f"\nJugements v2 : {len(v2)} | sorties invalides : {sum(j['exactitude'] == 'erreur_juge' for j in v2)} | "
      f"changements v1 -> v2 : {sum(j['exactitude'] != j['exactitude_v1'] for j in v2)}")