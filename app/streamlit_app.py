"""Étape 16 : tableau de bord et assistant documentaire RAG (corpus BBC News).
Lancement (PowerShell, à la racine du projet) :
  docker compose exec rag streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
puis ouvrir http://localhost:8501 dans le navigateur."""
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.rag import (K_CONTEXTE, K_RRF, N_FUSION, N_RERANK, STRATEGIE_CHUNKS, STRATEGIES,  # noqa: E402
                     Recherche, hote_ollama, repondre)
import donnees as D  # noqa: E402
import graphiques as G  # noqa: E402

st.set_page_config(page_title="Assistant documentaire BBC", page_icon="📰", layout="wide")

try:
    SECRETS = st.secrets
    OLLAMA_HOST_SECRET = SECRETS.get("ollama", {}).get("host")
except StreamlitSecretNotFoundError:
    SECRETS = {}
    OLLAMA_HOST_SECRET = None

if OLLAMA_HOST_SECRET:
    os.environ["OLLAMA_HOST"] = OLLAMA_HOST_SECRET

NOMS = {"bm25": "BM25 (système retenu)", "rrf_rerank": "RRF + reranking (approche avancée)",
        "dense": "Dense seul", "rrf": "RRF (BM25 + dense)", "bm25_rerank": "BM25 + reranking",
        "dense_rerank": "Dense + reranking"}
MODELES = {"model_a": "MiniLM-L6 (anglais)", "model_b": "BGE-small (anglais)",
           "model_c": "Paraphrase-multilingue MiniLM", "model_d_optionnel": "E5-small (multilingue)"}
COURT = {"qwen2.5:3b-instruct": "Qwen 2.5 3B", "llama3.2:3b": "Llama 3.2 3B"}
MOTS_VIDES = set("what which who whom when where why how does did the and for with that this from into "
                 "about after before were was have has had their there they them than then".split())


@st.cache_resource(show_spinner="Chargement du corpus et de l'index BM25…")
def charger_recherche():
    return Recherche(racine=str(RACINE))


def graphe(chart):
    """Graphique pleine largeur, compatible avec les anciennes et nouvelles versions de Streamlit."""
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:  # versions antérieures : paramètre use_container_width
        st.altair_chart(chart, use_container_width=True)


def tableau(df, **options):
    """Tableau pleine largeur, compatible avec les anciennes et nouvelles versions de Streamlit."""
    try:
        st.dataframe(df, hide_index=True, width="stretch", **options)
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True, **options)


def manquant(nom):
    st.info(f"Résultat non disponible : `results/{nom}`. Lance l'étape correspondante pour l'afficher.")


rech = charger_recherche()
cfg = rech.cfg
st.session_state.setdefault("historique", [])
st.session_state.setdefault("question", "")

# =============================== BARRE LATÉRALE ===============================
with st.sidebar:
    st.header("⚙️ Paramètres")
    machine = st.selectbox("Résultats de la machine", D.machines_disponibles())
    llm = st.selectbox("Modèle de langage", [cfg["llm"]["model"], cfg["llm"]["model_alt"]],
                       format_func=lambda m: COURT.get(m, m))
    comparer = st.toggle("Comparer les deux stratégies", value=False)
    strategie = st.radio("Stratégie de recherche", STRATEGIES, format_func=NOMS.get, disabled=comparer)
    categorie = st.selectbox("Filtrer par catégorie", ["Toutes"] + sorted(set(rech.categories)))
    k = st.slider("Passages envoyés au LLM", 3, 8, K_CONTEXTE, help=f"Valeur évaluée : {K_CONTEXTE}")

    st.divider()
    st.subheader("🖥️ État du système")
    etat = D.etat_ollama(hote_ollama(cfg))
    if etat is None:
        st.error("Ollama injoignable")
    else:
        st.success(f"Ollama connecté · {len(etat['installes'])} modèles installés")
        if etat["charges"]:
            for m in etat["charges"]:
                st.caption(f"En mémoire : {COURT.get(m['nom'], m['nom'])} · {m['pct_gpu']} % sur GPU")
                st.progress(min(m["pct_gpu"], 100) / 100)
        else:
            st.caption("Aucun modèle chargé en mémoire (chargement au premier appel).")
    st.caption(f"Index : {len(rech.chunks):,} passages ({STRATEGIE_CHUNKS}) · "
               f"{rech.chunks['doc_id'].nunique():,} articles".replace(",", " "))

# =============================== EN-TÊTE ===============================
st.title("📰 Assistant documentaire BBC News")
st.caption("Recherche documentaire augmentée par LLM (RAG) avec citation obligatoire des sources · "
           "Projet 7, Master 2 Data Science")

onglets = st.tabs(["💬 Assistant", "📚 Corpus", "🔎 Recherche", "🧪 Génération", "🕘 Session", "ℹ️ Méthodologie"])

# =============================== 1. ASSISTANT ===============================
with onglets[0]:
    def copier_exemple():
        choix = st.session_state.get("exemple", "—")
        if choix != "—":
            st.session_state["question"] = re.sub(r"^\[[^\]]+\]\s*", "", choix)

    exemples = D.exemples_questions()
    c_q, c_ex = st.columns([3, 2])
    with c_ex:
        if exemples:
            st.selectbox("Exemples du jeu de test", ["—"] + exemples, key="exemple", on_change=copier_exemple)
    with c_q:
        question = st.text_input("Votre question (en anglais)", key="question",
                                 placeholder="How old was screenwriter Debra Hill when she died?")
    lancer = st.button("🔍 Répondre", type="primary", disabled=not question.strip())

    def surligner(texte, q):
        """Met en gras les mots de la question présents dans le passage ; protège le symbole $ (LaTeX)."""
        mots = {m for m in re.findall(r"[a-z0-9£$]+", q.lower()) if len(m) > 3 and m not in MOTS_VIDES}
        texte = texte.replace("$", r"\$")
        for m in sorted(mots, key=len, reverse=True):
            texte = re.sub(rf"\b({re.escape(m)})\b", r"**\1**", texte)
        return texte

    def badges(texte):
        """Affiche les identifiants [bbc_...] comme des étiquettes de code."""
        return re.sub(r"\[([^\]]*bbc_\d+[^\]]*)\]", lambda m: " ".join(f"`{c}`" for c in re.findall(r"bbc_\d+", m.group(1))),
                      texte.replace("$", r"\$"))

    def afficher(res):
        if res["refus"]:
            st.markdown("##### ⛔ Information absente des documents")
        elif res["citations_hors_contexte"]:
            st.markdown("##### 🚨 Réponse avec citation inventée")
        elif res["sans_citation"]:
            st.markdown("##### ⚠️ Réponse sans citation")
        else:
            st.markdown("##### ✅ Réponse sourcée")
        with st.container(border=True):
            st.markdown(badges(res["reponse"]))
        if res["reserve"]:
            st.caption("ℹ️ Le modèle a ajouté une réserve : la réponse peut être incomplète.")
        debit = (res["tokens_reponse"] or 0) / (res["duree_eval_ms"] / 1000) if res.get("duree_eval_ms") else 0
        articles = len({p["doc_id"] for p in res["passages"]})
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Recherche", f"{res['recherche_ms']:.0f} ms")
        m2.metric("Génération", f"{res['generation_ms'] / 1000:.1f} s")
        m3.metric("Débit", f"{debit:.0f} tok/s" if debit else "—")
        m4.metric("Articles distincts", f"{articles}/{len(res['passages'])}")
        m5.metric("Citations", len(res["citations"]))
        if res["citations_hors_contexte"]:
            st.error(f"Identifiants cités absents du contexte : {res['citations_hors_contexte']}")

        t_sources, t_scores = st.tabs(["📄 Passages", "📊 Scores"])
        with t_sources:
            for p in res["passages"]:
                cite = p["doc_id"] in res["citations"]
                titre = f"{'✅' if cite else '▫️'} #{p['rang']} · {p['doc_id']} · {p['category']} · score {p['score']}"
                with st.expander(titre, expanded=cite and p["rang"] <= 2):
                    st.markdown(surligner(p["texte"], res["question"]))
        with t_scores:
            df = pd.DataFrame([{"passage": f"#{p['rang']} {p['doc_id']}", "score": p["score"],
                                "statut": "cité" if p["doc_id"] in res["citations"] else "non cité"}
                               for p in res["passages"]])
            graphe(G.barres(df, "score", "passage", "Score de pertinence", couleur="statut",
                                     couleurs={"cité": G.COULEUR_STRATEGIE["bm25"], "non cité": G.GRIS},
                                     format_val=".2f"))
            st.caption("BM25 : score lexical · RRF + reranking : score du cross-encoder. "
                       "Les échelles ne sont pas comparables entre stratégies.")

    def executer(strat):
        try:
            return repondre(question.strip(), rech, strat, llm, k=k,
                            categorie=None if categorie == "Toutes" else categorie)
        except requests.exceptions.ConnectionError:
            st.error("Ollama injoignable : docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d")
        except requests.exceptions.Timeout:
            st.error("Délai dépassé : le GPU est peut-être perdu (docker compose restart ollama).")
        return None

    if lancer:
        strategies = STRATEGIES if comparer else [strategie]
        resultats = {}
        for col, strat in zip(st.columns(len(strategies)), strategies):
            with col:
                st.subheader(NOMS[strat])
                with st.spinner("Recherche puis génération…"):
                    res = executer(strat)
                if res:
                    resultats[strat] = res
                    afficher(res)
                    st.session_state["historique"].append({
                        "heure": time.strftime("%H:%M:%S"), "question": question.strip(), "llm": COURT.get(llm, llm),
                        "strategie": strat, "categorie": categorie, "issue": "refus" if res["refus"] else "réponse",
                        "citations": len(res["citations"]), "recherche_ms": res["recherche_ms"],
                        "generation_s": round(res["generation_ms"] / 1000, 2), "reponse": res["reponse"]})
        if len(resultats) == 2:
            a, b = ({p["doc_id"] for p in resultats[s]["passages"]} for s in STRATEGIES)
            st.divider()
            st.markdown(f"**Comparaison :** {len(a & b)} article(s) commun(s) dans les deux contextes · "
                        f"recouvrement (Jaccard) **{len(a & b) / max(len(a | b), 1):.0%}** · "
                        f"seulement BM25 : {sorted(a - b) or '—'} · seulement RRF + reranking : {sorted(b - a) or '—'}")

# =============================== 2. CORPUS ===============================
with onglets[1]:
    stats, corp, chk = D.corpus_stats(), D.corpus(), D.stats_chunking()
    if corp is None:
        st.info("Corpus non trouvé : lance scripts/build_corpus.py.")
    else:
        c = st.columns(5)
        c[0].metric("Articles retenus", f"{len(corp):,}".replace(",", " "))
        if stats:
            c[1].metric("Articles bruts", stats["n_initial"])
            c[2].metric("Doublons retirés", stats["n_doublons_retires"])
        c[3].metric("Catégories", corp["category"].nunique())
        c[4].metric("Mots par article (médiane)", int(corp["n_words"].median()))
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Articles par catégorie**")
            cat = corp["category"].value_counts().rename_axis("categorie").reset_index(name="articles")
            graphe(G.barres(cat, "articles", "categorie", "Articles", format_val="d"))
        with g2:
            st.markdown("**Longueur des articles (mots)**")
            graphe(G.histogramme(corp[corp["n_words"] <= 1200], "n_words", "Mots", pas=50))
            st.caption(f"{int((corp['n_words'] > 1200).sum())} article(s) de plus de 1 200 mots non affiché(s).")
        if chk is not None:
            st.markdown("**Stratégies de découpage (chunking)**")
            c1, c2 = st.columns([1, 2])
            with c1:
                graphe(G.barres(chk, "n_chunks", "strategie", "Nombre de passages", format_val="d"))
            with c2:
                tableau(chk)
        if stats:
            st.caption(f"Source : Kaggle learn-ai-bbc · SHA-256 du fichier brut : `{stats['sha256_source'][:16]}…`")

# =============================== 3. RECHERCHE ===============================
with onglets[2]:
    bm = D.lire_csv(f"bm25_resume_{machine}.csv")
    st.markdown("#### Baseline BM25 (42 questions, niveau article)")
    if bm is None:
        manquant(f"bm25_resume_{machine}.csv")
    else:
        ligne = bm[bm["strategie"] == STRATEGIE_CHUNKS].iloc[0] if (bm["strategie"] == STRATEGIE_CHUNKS).any() else bm.iloc[0]
        c = st.columns(4)
        c[0].metric("Recall@5", f"{ligne['recall@5']:.3f}")
        c[1].metric("MRR@10", f"{ligne['mrr@10']:.3f}")
        c[2].metric("nDCG@5", f"{ligne['ndcg@5']:.3f}")
        c[3].metric("Latence médiane", f"{ligne['latence_mediane_ms']:.0f} ms")
        with st.expander("Tableau BM25 par stratégie de découpage"):
            tableau(bm)

    st.markdown("#### Modèles d'embeddings (recherche dense)")
    de, em = D.lire_csv(f"dense_resume_{machine}.csv"), D.lire_csv(f"embeddings_modeles_{machine}.csv")
    if de is None:
        manquant(f"dense_resume_{machine}.csv")
    else:
        strat_d = st.selectbox("Découpage", sorted(de["strategie"].unique()), key="strat_dense",
                               index=sorted(de["strategie"].unique()).index(STRATEGIE_CHUNKS)
                               if STRATEGIE_CHUNKS in set(de["strategie"]) else 0)
        d = de[de["strategie"] == strat_d].copy()
        d["modele"] = d["modele"].map(MODELES).fillna(d["modele"])
        d[["lo", "hi"]] = d["mrr_ic95"].apply(lambda s: pd.Series(D.bornes_ic(s)))
        ref = bm.loc[bm["strategie"] == strat_d, "mrr@10"].iloc[0] if bm is not None and (bm["strategie"] == strat_d).any() else None
        graphe(G.points_ic(d, "modele", "mrr@10", "lo", "hi", "MRR@10 (IC 95 %)", reference=ref,
                                    ref_libelle="BM25 (même découpage)"))
        st.caption("Ligne pointillée : BM25 sur le même découpage. Un intervalle qui chevauche la ligne : écart non démontré.")
    if em is not None:
        with st.expander("Troncature des passages par modèle (part des passages coupés)"):
            piv = em.pivot_table(index="modele", columns="strategie", values="pct_chunks_coupes").reset_index()
            tableau(piv, column_config={
                s: st.column_config.ProgressColumn(s, min_value=0, max_value=100, format="%.1f %%")
                for s in piv.columns if s != "modele"})

    st.markdown("#### Recherche hybride et reranking (ablation)")
    hy = D.lire_csv(f"hybride_resume_{machine}.csv")
    if hy is None:
        manquant(f"hybride_resume_{machine}.csv")
    else:
        c1, c2 = st.columns(2)
        mod_h = c1.selectbox("Modèle d'embedding", sorted(hy["modele"].unique()), key="mod_h",
                             format_func=lambda m: MODELES.get(m, m))
        strats_h = sorted(hy["strategie"].unique())
        strat_h = c2.selectbox("Découpage", strats_h, key="strat_h",
                               index=strats_h.index(STRATEGIE_CHUNKS) if STRATEGIE_CHUNKS in strats_h else 0)
        h = hy[(hy["modele"] == mod_h) & (hy["strategie"] == strat_h)].copy()
        h["variante_nom"] = h["variante"].map(NOMS)
        h["role"] = h["variante"].where(h["variante"].isin(G.COULEUR_STRATEGIE), "autre")
        couleurs = {**G.COULEUR_STRATEGIE, "autre": G.GRIS}
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**MRR@10 par variante**")
            graphe(G.barres(h, "mrr@10", "variante_nom", "MRR@10", couleur="role", couleurs=couleurs,
                                     domaine_x=[0, 1]))
        with g2:
            st.markdown("**Latence médiane de recherche (ms)**")
            graphe(G.barres(h, "lat_mediane_ms", "variante_nom", "ms", couleur="role", couleurs=couleurs,
                                     format_val=".0f"))
        st.caption("Bleu : système retenu · Orange : approche avancée · Gris : autres variantes de l'ablation.")

    dec = D.lire_csv(f"choix_decision_{machine}.csv")
    if dec is not None:
        st.markdown("#### Décision (règle fixée à l'avance)")
        stable = dec["choix"].value_counts()
        st.success(f"Stratégie retenue : **{NOMS.get(stable.index[0], stable.index[0])}** "
                   f"dans {stable.iloc[0]} configuration(s) sur {len(dec)}.")
        with st.expander("Détail de la décision par configuration"):
            tableau(dec)

    cf = D.lire_csv(f"confirmation_resume_{machine}.csv")
    if cf is not None:
        st.markdown("#### Jeu de confirmation (15 questions paraphrasées, jamais utilisées pour régler)")
        cf = cf.copy()
        cf[["lo", "hi"]] = cf["mrr_ic95"].apply(lambda s: pd.Series(D.bornes_ic(s)))
        cf["variante_nom"] = cf["variante"].map(NOMS)
        cf["role"] = cf["variante"].where(cf["variante"].isin(G.COULEUR_STRATEGIE), "autre")
        graphe(G.points_ic(cf, "variante_nom", "mrr@10", "lo", "hi", "MRR@10 (IC 95 %)", couleur="role",
                                    couleurs={**G.COULEUR_STRATEGIE, "autre": G.GRIS}))

    fa = D.lire_csv(f"index_faiss_{machine}.csv")
    if fa is not None:
        with st.expander("Index vectoriel FAISS : exact, HNSW, filtre par catégorie"):
            tableau(fa)

# =============================== 4. GÉNÉRATION ===============================
with onglets[3]:
    version = st.radio("Version du juge d'exactitude", ["v2", "v1"], horizontal=True,
                       help="v2 : prompt révisé une seule fois après diagnostic des erreurs de la v1.")
    tag = "_v2" if version == "v2" else ""
    gr = D.lire_csv(f"generations_resume_{machine}.csv")
    res_g = D.lire_csv(f"generation_resultats{tag}_{machine}.csv")
    fi = D.lire_csv(f"fiabilite_juge{tag}_{machine}.csv")
    cp = D.lire_csv(f"generation_comparaisons{tag}_{machine}.csv")

    if gr is not None:
        hc = [D.fraction(x) for x in gr["refus_hors_corpus"]]
        c = st.columns(5)
        c[0].metric("Réponses générées", int(gr["n"].sum()))
        c[1].metric("Citations inventées", int(gr["citations_inventees"].sum()))
        c[2].metric("Hors corpus refusées", f"{sum(a for a, _ in hc)}/{sum(b for _, b in hc)}")
        if fi is not None:
            tous = fi[fi["reponses_de"] == "tous"].set_index("dimension")
            c[3].metric("Kappa du juge (exactitude)", f"{tous.loc['exactitude', 'kappa_cohen']:.2f}")
            c[4].metric("Kappa du juge (fidélité)", f"{tous.loc['fidelite', 'kappa_cohen']:.2f}")
        st.warning("Le juge (Qwen 2.5 3B) a un accord **modéré** avec la référence, elle-même produite par un LLM "
                   "(Claude), pas par un humain : les niveaux absolus d'exactitude sont indicatifs ; les refus, "
                   "mesurés par une règle fixe, sont fiables.")

    if res_g is None:
        manquant(f"generation_resultats{tag}_{machine}.csv")
    else:
        r = res_g.copy()
        r["systeme"] = r["llm"].map(COURT).fillna(r["llm"]) + " · " + r["strategie"].map(NOMS).fillna(r["strategie"])
        st.markdown("**Issue des réponses (questions répondables, d'après le juge)**")
        long = r.melt(id_vars="systeme", value_vars=["correct", "partiel", "incorrect", "refus_a_tort"],
                      var_name="issue", value_name="part")
        long["issue"] = long["issue"].replace({"refus_a_tort": "refus à tort"})
        long["ordre"] = long["issue"].map({s: i for i, s in enumerate(G.COULEUR_STATUT)})
        graphe(G.empile_statuts(long, "systeme", "issue", "part"))

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Refus à tort (règle fixe, indépendante du juge)**")
            r["role"] = r["strategie"]
            graphe(G.barres(r, "refus_a_tort", "systeme", "Part des questions répondables", couleur="role",
                                     couleurs=G.COULEUR_STRATEGIE, format_val=".1%"))
        with g2:
            st.markdown("**Score d'exactitude (IC 95 %)**")
            r[["lo", "hi"]] = r["ic95"].apply(lambda s: pd.Series(D.bornes_ic(s)))
            graphe(G.points_ic(r, "systeme", "score_exactitude", "lo", "hi", "Score (correct = 1, partiel = 0,5)",
                                        couleur="role", couleurs=G.COULEUR_STRATEGIE))
        with st.expander("Tableau complet des résultats"):
            tableau(res_g)

    if cp is not None:
        st.markdown("**Comparaisons appariées du score d'exactitude**")
        cp = cp.copy()
        cp[["lo", "hi"]] = cp["ic95"].apply(lambda s: pd.Series(D.bornes_ic(s)))
        STRAT_COURT = {"bm25": "BM25", "rrf_rerank": "RRF + reranking"}

        def libelle(c):
            """'llmA/stratA - llmB/stratB' -> libellé court lisible."""
            (la, sa), (lb, sb) = [x.strip().split("/") for x in c.split(" - ")]
            if la == lb:
                return f"{COURT.get(la, la)} : {STRAT_COURT.get(sa, sa)} − {STRAT_COURT.get(sb, sb)}"
            return f"{STRAT_COURT.get(sa, sa)} : {COURT.get(la, la)} − {COURT.get(lb, lb)}"
        cp["comparaison"] = cp["comparaison"].apply(libelle)
        graphe(G.points_ic(cp, "comparaison", "delta", "lo", "hi", "Écart (IC 95 %)", reference=0.0,
                                    ref_libelle="aucune différence"))
        st.caption("Un intervalle qui traverse 0 : différence non démontrée. Intervalles non corrigés pour 4 comparaisons.")

    gens = D.lire_jsonl(f"generations_{machine}.jsonl", colonnes=["modele_llm", "generation_ms", "type"])
    g1, g2 = st.columns(2)
    if gens is not None:
        with g1:
            st.markdown("**Temps de génération par LLM**")
            gens = gens.assign(generation_s=gens["generation_ms"] / 1000,
                               modele_llm=gens["modele_llm"].map(COURT).fillna(gens["modele_llm"]))
            graphe(G.boites(gens[gens["generation_s"] < 30], "modele_llm", "generation_s", "Secondes",
                                     G.COULEUR_LLM))
            st.caption("Indicatif : une partie des mesures a eu lieu pendant une perte du GPU (à remesurer, étape 17).")
    if fi is not None:
        with g2:
            st.markdown("**Fiabilité du juge par LLM évalué**")
            tableau(fi, column_config={
                "kappa_cohen": st.column_config.ProgressColumn("kappa de Cohen", min_value=0, max_value=1, format="%.2f"),
                "accord_brut": st.column_config.ProgressColumn("accord brut", min_value=0, max_value=1, format="%.2f")})
    if gr is not None:
        with st.expander("Contrôles automatiques de format (refus, citations, réserves)"):
            tableau(gr)

# =============================== 5. SESSION ===============================
with onglets[4]:
    hist = pd.DataFrame(st.session_state["historique"])
    if hist.empty:
        st.info("Aucune question posée pendant cette session. Utilise l'onglet Assistant.")
    else:
        c = st.columns(4)
        c[0].metric("Questions posées", len(hist))
        c[1].metric("Refus", int((hist["issue"] == "refus").sum()))
        c[2].metric("Recherche médiane", f"{hist['recherche_ms'].median():.0f} ms")
        c[3].metric("Génération médiane", f"{hist['generation_s'].median():.1f} s")
        tableau(hist)
        st.download_button("⬇️ Exporter l'historique (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           file_name="historique_session.csv", mime="text/csv")

# =============================== 6. MÉTHODOLOGIE ===============================
with onglets[5]:
    st.markdown("#### Chaîne de traitement")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica"];
      Q [label="Question"]; B [label="BM25\\n(lexical)"]; E [label="BGE-small\\n+ FAISS (dense)"];
      F [label="Fusion RRF\\n(k=60)"]; R [label="Cross-encoder\\n(20 passages)"]; C [label="Contexte\\n5 passages + [bbc_id]"];
      L [label="LLM via Ollama\\n(Qwen / Llama)"]; A [label="Réponse citée\\nou refus"]; K [label="Contrôles\\n(refus, citations)"];
      Q -> B; Q -> E; B -> C [label=" système retenu", color="#257de0", fontcolor="#257de0"];
      B -> F; E -> F; F -> R; R -> C [label=" approche avancée", color="#f47230", fontcolor="#f47230"];
      C -> L; L -> A; A -> K;
    }""")
    st.markdown("#### Paramètres figés")
    tableau(pd.DataFrame([
        ("Corpus", "1 440 articles BBC News (Kaggle learn-ai-bbc, doublons retirés)"),
        ("Découpage", f"{STRATEGIE_CHUNKS} : phrases entières jusqu'à 150 mots, 1 phrase de chevauchement"),
        ("Embeddings", cfg["embeddings"]["model_b"]["name"]),
        ("Reranker", cfg["reranker"]["model"]),
        ("Fusion RRF", f"k = {K_RRF}, {N_FUSION} candidats par classement, {N_RERANK} passages reranké"),
        ("Contexte LLM", f"{K_CONTEXTE} passages, température {cfg['llm'].get('temperature', 0)}, seed {cfg.get('seed', 42)}"),
        ("LLM", f"{cfg['llm']['model']} et {cfg['llm']['model_alt']} via Ollama"),
    ], columns=["Élément", "Valeur"]))
    st.markdown("#### Limites à garder en tête")
    st.markdown("""
- Questions de test rédigées par un seul auteur, également concepteur du système (biais probable en faveur de BM25).
- Effet plafond de BM25 sur la récupération : intervalles de confiance larges, petits échantillons (42 + 15 questions).
- Juge LLM de 3B d'accord modéré, validé contre une annotation LLM et non humaine.
- Corpus modeste (1 440 articles), en anglais, sans titres, texte normalisé en minuscules.
- Latences mesurées sur une seule machine (GTX 1650, 4 Go), en partie pendant une perte du GPU.""")
