"""Chargement des données et des résultats pour l'interface (lecture seule, mis en cache).
Chaque fonction renvoie None si le fichier n'existe pas : l'interface affiche alors un message."""
import json
import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "results"
PROC = RACINE / "data" / "processed"
EVAL = RACINE / "data" / "eval"


def machines_disponibles():
    """Noms de machine présents dans results/ (suffixe des fichiers de résultats)."""
    noms = {p.stem[len("bm25_resume_"):] for p in RES.glob("bm25_resume_*.csv")}
    noms |= {p.stem[len("generations_resume_"):] for p in RES.glob("generations_resume_*.csv")}
    return sorted(noms) or ["pc1"]


@st.cache_data
def lire_csv(nom):
    chemin = RES / nom
    return pd.read_csv(chemin) if chemin.exists() else None


@st.cache_data
def lire_jsonl(nom, colonnes=None):
    """Lit un fichier JSON Lines ; 'colonnes' limite la mémoire (les passages sont lourds)."""
    chemin = RES / nom
    if not chemin.exists():
        return None
    lignes = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            d = json.loads(ligne)
            lignes.append({k: d.get(k) for k in colonnes} if colonnes else d)
    return pd.DataFrame(lignes)


@st.cache_data
def corpus():
    chemin = PROC / "corpus.csv"
    return pd.read_csv(chemin, usecols=["doc_id", "category", "n_words"]) if chemin.exists() else None


@st.cache_data
def corpus_stats():
    chemin = PROC / "corpus_stats.json"
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None


@st.cache_data
def stats_chunking():
    chemin = PROC / "chunking_stats.csv"
    return pd.read_csv(chemin) if chemin.exists() else None


@st.cache_data
def exemples_questions():
    """Deux questions par type, tirées du jeu de test (pour essayer l'assistant)."""
    fichiers = sorted(EVAL.glob("questions_*.csv"))
    if not fichiers:
        return []
    q = pd.concat([pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("") for f in fichiers])
    q = q[q["question"].str.strip() != ""].sort_values("question_id")
    return [f"[{r.type}] {r.question}" for r in q.groupby("type").head(2).itertuples()]


def bornes_ic(texte):
    """'[0.93 ; 1.00]' ou '[+0.00;+0.15]' -> (0.93, 1.00) ; valeurs manquantes -> (None, None)."""
    nombres = re.findall(r"[-+]?\d+(?:\.\d+)?", str(texte))
    return (float(nombres[0]), float(nombres[1])) if len(nombres) >= 2 else (None, None)


def fraction(texte):
    """'8/8' -> (8, 8)."""
    m = re.match(r"\s*(\d+)\s*/\s*(\d+)", str(texte))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def etat_ollama(hote):
    """Modèles installés et modèles chargés en mémoire (avec la part sur GPU), ou None si injoignable."""
    try:
        installes = [m["name"] for m in requests.get(f"{hote}/api/tags", timeout=2).json().get("models", [])]
        charges = []
        for m in requests.get(f"{hote}/api/ps", timeout=2).json().get("models", []):
            taille, vram = m.get("size") or 0, m.get("size_vram") or 0
            charges.append({"nom": m.get("name"), "pct_gpu": round(100 * vram / taille) if taille else 0})
        return {"installes": installes, "charges": charges}
    except (requests.exceptions.RequestException, ValueError):
        return None
