"""
Génère les figures du rapport LaTeX à partir des VRAIS fichiers de résultats.

Usage (dans le conteneur) :
    docker compose exec rag python rapport/scripts/generer_figures.py --machine marouen

Sortie : rapport/figures/*.pdf (vectoriel, sans titre : le titre va dans \\caption).
Chaque figure est indépendante : si un fichier manque, un avertissement est affiché
et le script passe à la suivante.
"""
import argparse
import re
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- réglages
RACINE = Path(__file__).resolve().parents[2]
SORTIE = RACINE / "rapport" / "figures"
RES = RACINE / "results"
PROC = RACINE / "data" / "processed"

BM25, AVANCE, AUTRE = "#257de0", "#f47230", "#9c9c9c"
QWEN, LLAMA = "#00b894", "#6a4ce2"
GRILLE = "#e3e3e3"
TAILLE = (6.3, 3.4)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#777", "xtick.color": "#333", "ytick.color": "#333",
    "legend.frameon": False, "pdf.fonttype": 42,
})

NOMS_MODELES = {
    "model_a": "MiniLM-L6 (model_a)",
    "model_b": "BGE-small (model_b)",
    "model_c": "para-multi-MiniLM (model_c)",
    "model_d_optionnel": "multilingual-e5-small (model_d)",
}


# ---------------------------------------------------------------- utilitaires
def lire(nom, dossier=RES):
    chemin = dossier / nom
    if not chemin.exists():
        raise FileNotFoundError(f"fichier absent : {chemin.relative_to(RACINE)}")
    df = pd.read_csv(chemin, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    return df


def ic(texte):
    """'[0.93 ; 1.00]' ou '-0.079 [-0.18;+0.02]' -> (borne_basse, borne_haute)."""
    if pd.isna(texte):
        return (np.nan, np.nan)
    crochets = re.search(r"\[(.*?)\]", str(texte))
    partie = crochets.group(1) if crochets else str(texte)
    nombres = re.findall(r"[-+]?\d*\.?\d+", partie.replace(",", "."))
    if len(nombres) < 2:
        return (np.nan, np.nan)
    return float(nombres[0]), float(nombres[1])


def nom_llm(x):
    x = str(x).lower()
    if "qwen" in x:
        return "Qwen 2.5 3B"
    if "llama" in x:
        return "Llama 3.2 3B"
    return str(x)


def nom_strat(x):
    return {"bm25": "BM25", "rrf_rerank": "RRF + rerank"}.get(str(x), str(x))


def couleur_variante(v):
    return {"bm25": BM25, "rrf_rerank": AVANCE}.get(v, AUTRE)


def grille_x(ax):
    ax.grid(axis="x", color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)


def grille_y(ax):
    ax.grid(axis="y", color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)


def sauver(fig, nom):
    fig.tight_layout()
    fig.savefig(SORTIE / f"{nom}.pdf")
    plt.close(fig)


def fr(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def points_ic(ax, labels, valeurs, bas, hauts, couleurs, ref=None, ref_label=None):
    """Graphique point + intervalle horizontal (du haut vers le bas)."""
    n = len(labels)
    y = np.arange(n)[::-1]
    for yi, v, b, h, c in zip(y, valeurs, bas, hauts, couleurs):
        if not np.isnan(b):
            ax.plot([b, h], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, yi, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
        ax.text((h if not np.isnan(h) else v) + 0.006, yi, fr(v), va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    if ref is not None:
        ax.axvline(ref, ls=":", color=BM25, lw=1, label=ref_label)
    grille_x(ax)


# ---------------------------------------------------------------- figures : données
def fig_categories(m):
    df = lire("corpus.csv", PROC)
    col = next(c for c in df.columns if c.lower() in ("category", "categorie", "catégorie"))
    n = df[col].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.barh(n.index, n.values, color=BM25, height=0.55)
    for i, v in enumerate(n.values):
        ax.text(v + 4, i, str(v), va="center", fontsize=8)
    ax.set_xlabel(f"Nombre d'articles (total : {n.sum()})")
    grille_x(ax)
    sauver(fig, "fig_categories")


def fig_longueurs(m):
    df = lire("corpus.csv", PROC)
    col_cat = next(c for c in df.columns if c.lower() in ("category", "categorie", "catégorie"))
    col_len = next((c for c in df.columns if c.lower() in ("n_mots", "nb_mots", "mots", "longueur")), None)
    if col_len is None:
        col_txt = next(c for c in df.columns if c.lower() in ("text", "texte"))
        longueurs = df[col_txt].astype(str).str.split().str.len()
    else:
        longueurs = df[col_len]
    fig, ax = plt.subplots(figsize=TAILLE)
    ax.hist(longueurs, bins=50, color=BM25, edgecolor="white", lw=0.4)
    med = float(np.median(longueurs))
    ax.axvline(med, color="#333", ls="--", lw=1, label=f"médiane : {med:.0f} mots")
    ax.set_xlabel("Longueur de l'article (mots)")
    ax.set_ylabel("Nombre d'articles")
    ax.legend()
    grille_y(ax)
    sauver(fig, "fig_longueurs")
    print(f"      (catégories : {df[col_cat].nunique()}, articles : {len(df)})")


def fig_chunks(m):
    df = lire("chunking_stats.csv", PROC)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    couleurs = [AVANCE if s == "sent_150" else AUTRE for s in df["strategie"]]
    axes[0].bar(df["strategie"], df["n_chunks"], color=couleurs, width=0.55)
    axes[0].set_ylabel("Nombre de passages")
    for i, v in enumerate(df["n_chunks"]):
        axes[0].text(i, v + 80, f"{int(v)}", ha="center", fontsize=8)
    axes[1].bar(df["strategie"], df["mots_moyen"], color=couleurs, width=0.55)
    axes[1].set_ylabel("Mots par passage (moyenne)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        grille_y(ax)
    sauver(fig, "fig_chunks")


# ---------------------------------------------------------------- figures : recherche
def fig_embeddings(m):
    dense = lire(f"dense_resume_{m}.csv")
    bm = lire(f"bm25_resume_{m}.csv")
    ref = float(bm.loc[bm["strategie"] == "sent_150", "mrr@10"].iloc[0])
    d = dense[dense["strategie"] == "sent_150"].copy()
    b = bm[bm["strategie"] == "sent_150"].iloc[0]
    labels = ["BM25 (référence)"] + [NOMS_MODELES.get(x, x) for x in d["modele"]]
    vals = [ref] + list(d["mrr@10"])
    ics = [ic(b["mrr_ic95"])] + [ic(x) for x in d["mrr_ic95"]]
    couleurs = [BM25] + [AVANCE if x == "model_b" else AUTRE for x in d["modele"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    points_ic(ax, labels, vals, [i[0] for i in ics], [i[1] for i in ics], couleurs, ref, "BM25")
    ax.set_xlabel("MRR@10 sur sent_150 (point) et IC 95 % (trait)")
    sauver(fig, "fig_embeddings")


def fig_troncature(m):
    df = lire(f"embeddings_modeles_{m}.csv")
    p = df.pivot_table(index="modele", columns="strategie", values="pct_chunks_coupes")
    p.index = [NOMS_MODELES.get(i, i) for i in p.index]
    fig, ax = plt.subplots(figsize=TAILLE)
    strategies = list(p.columns)
    largeur = 0.8 / len(strategies)
    gris = ["#c7c7c7", "#9c9c9c", "#5f5f5f"]
    for j, s in enumerate(strategies):
        y = np.arange(len(p)) + j * largeur
        ax.barh(y, p[s].values, height=largeur * 0.9, color=gris[j % 3], label=s)
    ax.set_yticks(np.arange(len(p)) + largeur * (len(strategies) - 1) / 2)
    ax.set_yticklabels(p.index)
    ax.set_xlabel("Passages tronqués par le modèle (%)")
    ax.legend(title="Découpage", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    grille_x(ax)
    sauver(fig, "fig_troncature")


def _hybride_primaire(m):
    df = lire(f"hybride_resume_{m}.csv")
    d = df[(df["modele"] == "model_b") & (df["strategie"] == "sent_150")].copy()
    ordre = ["bm25", "dense", "rrf", "bm25_rerank", "dense_rerank", "rrf_rerank"]
    d["o"] = d["variante"].map({v: i for i, v in enumerate(ordre)})
    return d.sort_values("o")


def fig_ablation(m):
    d = _hybride_primaire(m)
    ics = [ic(x) for x in d["mrr_ic95"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ref = float(d.loc[d["variante"] == "bm25", "mrr@10"].iloc[0])
    points_ic(ax, list(d["variante"]), list(d["mrr@10"]), [i[0] for i in ics], [i[1] for i in ics],
              [couleur_variante(v) for v in d["variante"]], ref, "BM25")
    ax.set_xlabel("MRR@10 (BGE-small, sent_150) : point et IC 95 %")
    sauver(fig, "fig_ablation")


def fig_compromis(m):
    d = _hybride_primaire(m)
    fig, ax = plt.subplots(figsize=TAILLE)
    decalages = {"bm25_rerank": (6, 6), "rrf_rerank": (-58, -12), "dense_rerank": (6, -10)}
    for _, r in d.iterrows():
        c = couleur_variante(r["variante"])
        ax.scatter(r["lat_mediane_ms"], r["mrr@10"], s=60, color=c, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(r["variante"], (r["lat_mediane_ms"], r["mrr@10"]),
                    xytext=decalages.get(r["variante"], (6, 4)), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Latence médiane de recherche (ms, échelle log)")
    ax.set_ylabel("MRR@10")
    ax.grid(color=GRILLE, lw=0.6)
    ax.set_axisbelow(True)
    sauver(fig, "fig_compromis")


def fig_forest(m):
    df = lire(f"hybride_comparaisons_{m}.csv")
    d = df[(df["modele"] == "model_b") & (df["strategie"] == "sent_150")].copy()
    ics = [ic(x) for x in d["d_mrr_ic95"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    y = np.arange(len(d))[::-1]
    for yi, (_, r), (b, h) in zip(y, d.iterrows(), ics):
        c = AVANCE if r["comparaison"].strip() == "rrf_rerank - bm25" else "#555"
        ax.plot([b, h], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(r["d_mrr"], yi, "s", ms=6, color=c, zorder=3)
        ax.text(h + 0.005, yi, f"{r['d_mrr']:+.3f} [{b:+.2f} ; {h:+.2f}]".replace(".", ","),
                va="center", fontsize=8)
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d["comparaison"])
    ax.set_xlabel("Différence appariée de MRR@10 et IC 95 % (traverse 0 = non démontré)")
    lo = min(i[0] for i in ics)
    hi = max(i[1] for i in ics)
    ax.set_xlim(lo - 0.03, hi + 0.12)
    grille_x(ax)
    sauver(fig, "fig_comparaisons")


def fig_confirmation(m):
    d = lire(f"confirmation_resume_{m}.csv")
    ics = [ic(x) for x in d["mrr_ic95"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ref = float(d.loc[d["variante"] == "bm25", "mrr@10"].iloc[0])
    points_ic(ax, list(d["variante"]), list(d["mrr@10"]), [i[0] for i in ics], [i[1] for i in ics],
              [couleur_variante(v) for v in d["variante"]], ref, "BM25")
    ax.set_xlabel("MRR@10 sur le jeu de confirmation (15 questions) : point et IC 95 %")
    sauver(fig, "fig_confirmation")


def fig_faiss(m):
    d = lire(f"index_faiss_{m}.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    couleurs = [BM25 if "hnsw" in s else AUTRE for s in d["systeme"]]
    ax.barh(d["systeme"][::-1], d["latence_ms"][::-1], color=couleurs[::-1], height=0.55)
    for i, v in enumerate(d["latence_ms"][::-1]):
        ax.text(v * 1.15, i, f"{fr(v, 2)} ms", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Latence de recherche par question (ms, échelle log, sans encodage)")
    grille_x(ax)
    sauver(fig, "fig_faiss")


# ---------------------------------------------------------------- figures : génération
def _gen(m):
    nom = f"generation_resultats_v2_{m}.csv"
    if not (RES / nom).exists():
        nom = f"generation_resultats_{m}.csv"
    d = lire(nom)
    d["systeme"] = d["llm"].map(nom_llm) + "\n" + d["strategie"].map(nom_strat)
    return d


def fig_issues(m):
    d = _gen(m)
    cats = [("correct", "Correct", "#0aac23"), ("partiel", "Partiel", "#fbb315"),
            ("incorrect", "Incorrect", "#dc3c3d"), ("refus_a_tort", "Refus à tort", "#9c9c9c")]
    fig, ax = plt.subplots(figsize=TAILLE)
    gauche = np.zeros(len(d))
    for col, lab, c in cats:
        part = 100 * d[col].astype(float) / d["n_repondables"].astype(float)
        ax.barh(d["systeme"], part, left=gauche, color=c, label=lab, height=0.55,
                edgecolor="white", lw=1, hatch="///" if col == "refus_a_tort" else None)
        gauche += part.values
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Part des questions répondables (%)  - exactitude notée par le juge LLM v2")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=8)
    sauver(fig, "fig_issues")


def fig_refus(m):
    d = _gen(m)
    v = d["refus_a_tort"].astype(float)
    pct = 100 * v / d["n_repondables"].astype(float) if (v % 1 == 0).all() and v.max() >= 1 else 100 * v
    couleurs = [QWEN if "Qwen" in s else LLAMA for s in d["systeme"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for i, (s, p, c, st) in enumerate(zip(d["systeme"], pct, couleurs, d["strategie"])):
        ax.barh(i, p, color=c, height=0.55, hatch="///" if st == "rrf_rerank" else None, edgecolor="white")
        ax.text(p + 0.2, i, f"{fr(p, 1)} %", va="center", fontsize=8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d["systeme"])
    ax.invert_yaxis()
    ax.set_xlabel("Questions répondables refusées à tort (%)")
    grille_x(ax)
    sauver(fig, "fig_refus")


def fig_kappa(m):
    lignes = []
    for version, nom in [("v1", f"fiabilite_juge_{m}.csv"), ("v2", f"fiabilite_juge_v2_{m}.csv")]:
        if not (RES / nom).exists():
            print(f"      avertissement : {nom} absent")
            continue
        d = lire(nom)
        # ligne globale = celle qui porte le plus de réponses pour chaque dimension
        g = d.loc[d.groupby("dimension")["n"].idxmax()]
        for _, r in g.iterrows():
            lignes.append((version, r["dimension"], float(r["kappa_cohen"])))
    t = pd.DataFrame(lignes, columns=["version", "dimension", "kappa"])
    dims = list(dict.fromkeys(t["dimension"]))
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    largeur = 0.35
    for j, (version, c) in enumerate([("v1", "#9c9c9c"), ("v2", BM25)]):
        sous = t[t["version"] == version].set_index("dimension").reindex(dims)
        x = np.arange(len(dims)) + (j - 0.5) * largeur
        ax.bar(x, sous["kappa"], width=largeur * 0.9, color=c, label=f"juge {version}")
        for xi, k in zip(x, sous["kappa"]):
            if not np.isnan(k):
                ax.text(xi, k + 0.015, fr(k), ha="center", fontsize=8)
    ax.axhline(0.6, ls="--", color="#dc3c3d", lw=1, label="seuil visé (0,60)")
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Kappa de Cohen")
    ax.legend(fontsize=8)
    grille_y(ax)
    sauver(fig, "fig_kappa")


def fig_latences(m):
    r = lire(f"latences_resume_recherche_{m}.csv")
    r = r.rename(columns={r.columns[0]: "etape"}).set_index("etape")
    g = lire(f"latences_resume_generation_{m}.csv")
    noms = {"total_bm25_ms": ("Recherche BM25", BM25),
            "encodage_question_ms": ("Encodage question (BGE)", AUTRE),
            "faiss_exact_ms": ("Recherche FAISS", AUTRE),
            "rerank_20_passages_ms": ("Reranking (20 passages)", AVANCE),
            "total_rrf_rerank_ms": ("Recherche RRF + rerank", AVANCE)}
    lignes = [(lab, float(r.loc[k, "mediane_ms"]), c) for k, (lab, c) in noms.items() if k in r.index]
    for _, x in g.iterrows():
        lignes.append((f"Génération {nom_llm(x['llm'])}", float(x["generation_mediane_s"]) * 1000,
                       QWEN if "qwen" in str(x["llm"]).lower() else LLAMA))
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, (lab, v, c) in enumerate(lignes):
        ax.barh(i, v, color=c, height=0.55)
        txt = f"{fr(v, 0)} ms" if v < 1000 else f"{fr(v / 1000, 1)} s"
        ax.text(v * 1.15, i, txt, va="center", fontsize=8)
    ax.set_yticks(range(len(lignes)))
    ax.set_yticklabels([l[0] for l in lignes])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, max(l[1] for l in lignes) * 6)
    ax.set_xlabel("Temps médian (ms, échelle log) - mesure contrôlée")
    grille_x(ax)
    sauver(fig, "fig_latences")


# ---------------------------------------------------------------- programme principal
FIGURES = [
    ("fig_categories", fig_categories), ("fig_longueurs", fig_longueurs), ("fig_chunks", fig_chunks),
    ("fig_embeddings", fig_embeddings), ("fig_troncature", fig_troncature),
    ("fig_ablation", fig_ablation), ("fig_compromis", fig_compromis), ("fig_comparaisons", fig_forest),
    ("fig_confirmation", fig_confirmation), ("fig_faiss", fig_faiss),
    ("fig_issues", fig_issues), ("fig_refus", fig_refus), ("fig_kappa", fig_kappa),
    ("fig_latences", fig_latences),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="marouen")
    ap.add_argument("--debug", action="store_true", help="affiche le détail des erreurs")
    a = ap.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    ok = 0
    for nom, f in FIGURES:
        try:
            f(a.machine)
            print(f"[OK]            {nom}.pdf")
            ok += 1
        except Exception as e:
            print(f"[AVERTISSEMENT] {nom} non générée : {e}")
            if a.debug:
                traceback.print_exc()
    print(f"\n{ok}/{len(FIGURES)} figures écrites dans {SORTIE.relative_to(RACINE)}/")