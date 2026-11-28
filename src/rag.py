"""Pipeline RAG : récupération (BM25 ou RRF + reranking), construction du contexte,
prompt à citations obligatoires, appel à Ollama et contrôle des citations."""
import os
import re
import time

import faiss
import numpy as np
import pandas as pd
import requests
import yaml
from rank_bm25 import BM25Okapi

# --- Paramètres figés (identiques aux étapes 12 et 13) ---
STRATEGIE_CHUNKS = "sent_150"
CLE_EMBEDDING = "model_b"
K_RRF, N_FUSION, N_RERANK = 60, 50, 20
K_CONTEXTE = 5                       # nombre de passages envoyés au LLM
STRATEGIES = ["bm25", "rrf_rerank"]  # baseline retenue / approche avancée comparée

# Phrase de refus imposée au LLM (détectée telle quelle dans la réponse)
REFUS = "I don't have enough information in the provided documents to answer this question."

PROMPT_SYSTEME = f"""You are a document assistant. Answer the question using ONLY the passages provided.
Rules:
1. End every sentence of your answer with the identifier(s) of the passage(s) that support it, in square brackets, for example [bbc_123].
2. Use only identifiers that appear in the passages. Never invent an identifier.
3. Do not use any knowledge that is not in the passages.
4. If the passages do not contain the answer, reply exactly: {REFUS}
5. If the passages give only part of the answer, state what they support and say what is missing.
6. Answer in English, in at most 4 sentences."""


def jetons(texte):
    """Même tokenisation que la baseline BM25 (étape 10)."""
    return re.findall(r"[a-z0-9£$]+", texte.lower())


class Recherche:
    """Charge le corpus découpé, BM25 et (à la demande) le dense, FAISS et le reranker."""

    def __init__(self, racine=".", config="config.yaml"):
        self.racine = racine
        with open(os.path.join(racine, config), "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.chunks = pd.read_csv(os.path.join(racine, "data/processed", f"chunks_{STRATEGIE_CHUNKS}.csv"))
        self.textes = self.chunks["text"].tolist()
        self.doc_ids = self.chunks["doc_id"].to_numpy()
        self.categories = self.chunks["category"].to_numpy()
        self.bm25 = BM25Okapi([jetons(t) for t in self.textes])
        self._dense_charge = False

    def _charger_dense(self):
        """Chargement paresseux : BM25 seul n'a pas besoin des modèles neuronaux."""
        if self._dense_charge:
            return
        from sentence_transformers import CrossEncoder, SentenceTransformer
        m = self.cfg["embeddings"][CLE_EMBEDDING]
        device = self.cfg["embeddings"].get("device", "cpu")
        self.modele = SentenceTransformer(m["name"], device=device)
        self.prefixe_q = m.get("query_prefix", "")
        self.reranker = CrossEncoder(self.cfg["reranker"]["model"], device=device)
        dossier = os.path.join(self.racine, "indexes/faiss")
        self.index = faiss.read_index(os.path.join(dossier, "exact.faiss"))
        self.index_cat = {c: faiss.read_index(os.path.join(dossier, f"cat_{c}.faiss"))
                          for c in sorted(set(self.categories))}
        assert self.index.ntotal == len(self.chunks), "index FAISS et chunks de tailles différentes"
        self._dense_charge = True

    def _ordre_bm25(self, question, categorie):
        scores = self.bm25.get_scores(jetons(question))
        if categorie:
            scores = np.where(self.categories == categorie, scores, -np.inf)
        return np.argsort(-scores, kind="stable"), scores

    def _ordre_dense(self, question, categorie):
        qv = self.modele.encode([self.prefixe_q + question], normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True).astype("float32")
        index = self.index_cat[categorie] if categorie else self.index
        _, ids = index.search(qv, N_FUSION)
        return [int(i) for i in ids[0] if i >= 0]

    def rechercher(self, question, strategie="bm25", k=K_CONTEXTE, categorie=None):
        """Renvoie les k meilleurs passages : liste de dicts avec rang, identifiants, texte et score."""
        if strategie not in STRATEGIES:
            raise ValueError(f"stratégie inconnue : {strategie} (attendu : {STRATEGIES})")
        if strategie == "bm25":
            ordre, scores = self._ordre_bm25(question, categorie)
            choisis = [(int(i), float(scores[i])) for i in ordre[:k] if np.isfinite(scores[i])]
        else:
            self._charger_dense()
            o_bm, _ = self._ordre_bm25(question, categorie)
            o_de = self._ordre_dense(question, categorie)
            cumul = {}  # fusion RRF des deux classements (50 premiers de chacun)
            for ordre in (o_bm[:N_FUSION], o_de[:N_FUSION]):
                for rang, i in enumerate(ordre, 1):
                    cumul[int(i)] = cumul.get(int(i), 0.0) + 1.0 / (K_RRF + rang)
            fusion = [i for i, _ in sorted(cumul.items(), key=lambda x: (-x[1], x[0]))]
            if categorie:
                fusion = [i for i in fusion if self.categories[i] == categorie]
            tete = fusion[:N_RERANK]
            scores = np.asarray(self.reranker.predict([(question, self.textes[i]) for i in tete],
                                                      show_progress_bar=False), dtype=float)
            choisis = sorted(zip(tete, scores.tolist()), key=lambda x: (-x[1], x[0]))[:k]
        return [{"rang": r, "chunk_id": self.chunks.at[i, "chunk_id"], "doc_id": self.doc_ids[i],
                 "category": self.categories[i], "texte": self.textes[i], "score": round(s, 4)}
                for r, (i, s) in enumerate(choisis, 1)]


def construire_contexte(passages):
    """Bloc de contexte : chaque passage est précédé de l'identifiant de son article."""
    return "\n\n".join(f"[{p['doc_id']}] (category: {p['category']})\n{p['texte']}" for p in passages)


def construire_messages(question, passages):
    contenu = f"Passages:\n\n{construire_contexte(passages)}\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": PROMPT_SYSTEME}, {"role": "user", "content": contenu}]


def hote_ollama(cfg):
    """La variable d'environnement (définie par docker-compose) prime sur config.yaml."""
    return os.getenv("OLLAMA_HOST", cfg["llm"].get("host", "http://ollama:11434")).rstrip("/")


def appeler_ollama(messages, modele, cfg, timeout=300):
    """Appel non streamé à l'API chat d'Ollama ; renvoie le texte et les compteurs de temps."""
    options = {"temperature": float(cfg["llm"].get("temperature", 0.0)),
               "seed": int(cfg["llm"].get("seed", 42)), "num_ctx": 4096}
    t0 = time.perf_counter()
    r = requests.post(f"{hote_ollama(cfg)}/api/chat", timeout=timeout,
                      json={"model": modele, "messages": messages, "stream": False,
                            "options": options, "keep_alive": "10m"})
    r.raise_for_status()
    d = r.json()
    ns = 1e6  # Ollama mesure en nanosecondes -> millisecondes
    return {"texte": d["message"]["content"].strip(),
            "generation_ms": round((time.perf_counter() - t0) * 1000, 1),
            "chargement_ms": round(d.get("load_duration", 0) / ns, 1),
            "tokens_prompt": d.get("prompt_eval_count"), "tokens_reponse": d.get("eval_count"),
            "duree_eval_ms": round(d.get("eval_duration", 0) / ns, 1)}


def analyser_reponse(texte, passages):
    """Classe la réponse (refus total, réponse avec réserve, réponse) et contrôle les citations."""
    normal = texte.replace("’", "'").lower()
    sans_crochets = re.sub(r"\[[^\]]*\]", "", normal).strip()
    marqueurs = ("i don't have enough information", "i do not have enough information")
    refus = sans_crochets.startswith(marqueurs)                      # la réponse EST un refus
    reserve = (not refus) and any(m in normal for m in marqueurs)    # réponse + phrase de refus ajoutée
    citees = []
    for groupe in re.findall(r"\[([^\]]+)\]", texte):
        for c in re.findall(r"bbc_\d+", groupe):
            if c not in citees:
                citees.append(c)
    contexte = {p["doc_id"] for p in passages}
    return {"refus": refus, "reserve": reserve, "citations": citees,
            "citations_hors_contexte": [c for c in citees if c not in contexte],
            "citation_sur_refus": refus and bool(citees),
            "sans_citation": (not refus) and not citees}

def repondre(question, recherche, strategie, modele_llm, k=K_CONTEXTE, categorie=None):
    """Chaîne complète : question -> passages -> prompt -> LLM -> réponse analysée."""
    t0 = time.perf_counter()
    passages = recherche.rechercher(question, strategie, k, categorie)
    t_recherche = round((time.perf_counter() - t0) * 1000, 1)
    gen = appeler_ollama(construire_messages(question, passages), modele_llm, recherche.cfg)
    return {"question": question, "strategie": strategie, "modele_llm": modele_llm,
            "reponse": gen["texte"], **analyser_reponse(gen["texte"], passages),
            "passages": passages, "recherche_ms": t_recherche,
            **{k2: v for k2, v in gen.items() if k2 != "texte"}}