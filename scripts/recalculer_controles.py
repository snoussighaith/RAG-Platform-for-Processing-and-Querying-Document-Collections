"""Réapplique le détecteur actuel (refus, réserve, citations) à toutes les générations déjà
enregistrées, pour que toutes les lignes soient analysées avec la même règle. Copie de sécurité .bak."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import analyser_reponse  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--machine", default="pc1")
args = parser.parse_args()

chemin = Path("results") / f"generations_{args.machine}.jsonl"
shutil.copyfile(chemin, chemin.with_suffix(".jsonl.bak"))
lignes, changes, sans_reserve = [], 0, 0
with open(chemin, encoding="utf-8") as f:
    for ligne in f:
        r = json.loads(ligne)
        if "reserve" not in r:
            sans_reserve += 1
        nouveau = analyser_reponse(r["reponse"], r["passages"])
        if any(r.get(k) != v for k, v in nouveau.items()):
            changes += 1
        r.update(nouveau)
        r["attendu_cite"] = any(c in r.get("attendus", []) for c in r["citations"])
        lignes.append(r)
tmp = chemin.with_suffix(".jsonl.tmp")
with open(tmp, "w", encoding="utf-8") as f:
    for r in lignes:
        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
tmp.replace(chemin)
cles = [(r["question_id"], r["modele_llm"], r["strategie"]) for r in lignes]
print(f"Lignes : {len(lignes)} | doublons : {len(cles) - len(set(cles))} | "
      f"lignes sans champ 'reserve' (ancien détecteur) : {sans_reserve} | lignes modifiées : {changes}")
print(f"Copie de sécurité : {chemin.with_suffix('.jsonl.bak')}")
