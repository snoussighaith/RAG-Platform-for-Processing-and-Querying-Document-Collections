# Plateforme RAG pour l'interrogation d'une collection documentaire (BBC News)

Projet 7 du Master 2 Data Science : un **assistant documentaire** qui répond aux questions à partir
d'une collection d'articles, **en citant ses sources**, et qui **refuse de répondre** quand
l'information n'est pas dans les documents. Le projet compare une méthode de référence (BM25)
à une approche avancée (recherche hybride BM25 + dense fusionnée par RRF, puis reranking
cross-encoder), de la recherche des passages jusqu'à la génération de la réponse.

**Problématique** : comment rechercher et exploiter efficacement l'information d'une collection
documentaire tout en garantissant la traçabilité des réponses générées ?

---

## Principaux résultats

Toutes les valeurs ci-dessous sont mesurées (fichiers dans `results/`, machine `marouen`).

### Recherche des passages (42 questions, évaluation au niveau article)

| Système | Recall@5 | MRR@10 | Latence médiane |
|---|---|---|---|
| **BM25 (système retenu)** | 0,976 | 0,922 | 21 ms |
| Dense seul (BGE-small) | 0,964 | 0,863 | — |
| RRF (BM25 + dense) | 1,000 | 0,917 | — |
| **RRF + reranking (approche avancée)** | 0,964 | 0,960 | 459 ms |

- L'avantage de l'approche avancée sur BM25 **n'est pas démontré** : écart de MRR de +0,039,
  intervalle de confiance bootstrap apparié [−0,01 ; +0,10].
- Une règle de décision **fixée avant les résultats** retient BM25, le plus simple non battu,
  dans les 6 configurations testées.
- Sur un **jeu de confirmation** de 15 questions paraphrasées, jamais utilisées pour régler
  quoi que ce soit, BM25 perd un article que toutes les autres variantes retrouvent (signal,
  non démontré).
- Le reranker représente 91 % du coût de la recherche avancée (418 ms sur 459 ms).

### Génération des réponses (65 questions × 2 stratégies × 2 LLM = 260 réponses)

| | Qwen 2.5 3B + BM25 | Qwen + RRF + reranking | Llama 3.2 3B + BM25 | Llama + RRF + reranking |
|---|---|---|---|---|
| Citations inventées | 0 | 0 | 0 | 0 |
| Questions hors corpus refusées | 8/8 | 7/8 | 8/8 | 8/8 |
| Refus à tort (questions répondables) | 1,8 % | **12,3 %** | 1,8 % | 7,0 % |

- Temps de génération (mesure contrôlée, GPU) : **5,6 s** en médiane pour Qwen et **9,3 s** pour Llama
  (en partie sur CPU) ; la génération domine le temps de réponse.
- **Un meilleur retrieval ne donne pas automatiquement de meilleures réponses** : avec
  RRF + reranking, l'article attendu est plus souvent dans le contexte, mais les LLM refusent
  plus souvent de répondre.
- L'exactitude et la fidélité sont notées par un juge LLM (Qwen 3B), dont l'accord avec une
  annotation de référence est **modéré** (kappa de 0,42 en exactitude et 0,57 en fidélité).
  Cette référence a été produite par un LLM plus puissant et non par un humain. Les niveaux
  absolus d'exactitude sont donc indicatifs ; les refus, mesurés par une règle fixe, sont fiables.

---

## Architecture

```
                         ┌──────────── système retenu ────────────┐
Question ──► BM25 ───────┤                                        ├──► Contexte : 5 passages
   │                     └──► Fusion RRF ──► Cross-encoder ───────┘    précédés de [bbc_id]
   └──────► BGE-small + FAISS ──┘   (k = 60)   (20 passages)                │
                                    └──── approche avancée ────┘            ▼
                                                              LLM via Ollama (Qwen / Llama)
                                                                            │
                                                         Réponse citée ou refus explicite
                                                                            │
                                                  Contrôles : refus, citations inventées
```

| Brique | Choix | Raison |
|---|---|---|
| Corpus | 1 440 articles BBC News (Kaggle `learn-ai-bbc`, doublons retirés) | Articles factuels, longs, étiquetés en 5 catégories |
| Découpage | `sent_150` : phrases entières jusqu'à 150 mots | Citations lisibles ; 3 stratégies comparées |
| Embeddings | `BAAI/bge-small-en-v1.5` | Meilleur des 4 modèles comparés en anglais |
| Index vectoriel | FAISS (exact, HNSW, un index par catégorie) | HNSW ne perd aucun voisin ici, mais le gain est négligeable à cette taille |
| Lexical | `rank_bm25` | Baseline très forte sur ce corpus |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Améliore le classement du dense |
| LLM | `qwen2.5:3b-instruct`, `llama3.2:3b` via Ollama | Tiennent dans 4 Go de VRAM |
| Orchestration | Code écrit à la main (`src/rag.py`) | Chaque étape est visible et mesurable |
| Interface | Streamlit | Démonstration et tableau de bord |

---

## Installation

Prérequis : **Docker Desktop** (avec WSL2 sous Windows) et **Git**. Un GPU NVIDIA est
recommandé pour les LLM ; sans GPU, la génération fonctionne mais elle est beaucoup plus lente.

```powershell
git clone https://github.com/snoussighaith/RAG-Platform-for-Processing-and-Querying-Document-Collections.git
cd RAG-Platform-for-Processing-and-Querying-Document-Collections
# créer un fichier .env contenant les identifiants de l'API Kaggle (voir la documentation Kaggle)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose exec ollama ollama pull qwen2.5:3b-instruct
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec rag python scripts/download_models.py
docker compose exec rag python scripts/smoke_test.py
```

Sans GPU, remplacer la ligne `up` par `docker compose up -d --build`.

Deux services Docker : `rag` (Python 3.12, PyTorch CPU, recherche et évaluation) et `ollama`
(LLM sur GPU). Les versions exactes des bibliothèques sont dans `requirements.lock.txt`.

---

## Reconstruire le projet en une commande

```powershell
docker compose exec rag python scripts/reconstruire.py --machine <nom> --niveau recherche
```

| Niveau | Ce qui est reconstruit | Durée indicative |
|---|---|---|
| `index` | Données brutes (téléchargées si absentes) → corpus → passages → vecteurs → index FAISS | environ 35 min |
| `recherche` | + toutes les évaluations de la recherche et le notebook de préparation | + 15 min |
| `tout` | + génération des 260 réponses, juge LLM, évaluation de la génération, latences | + 1 h 30 (Ollama et GPU nécessaires) |

Les étapes longues **reprennent là où elles s'étaient arrêtées** en cas d'interruption.
Graine aléatoire : 42 partout ; LLM à température 0. Le notebook vérifie que le corpus
reconstruit est identique à celui utilisé et que l'empreinte SHA-256 du fichier brut n'a
pas changé.

---

## Utiliser l'assistant

```powershell
docker compose exec rag streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

Puis ouvrir **http://localhost:8501**. L'interface comporte 6 onglets : Assistant, Corpus,
Recherche, Génération, Session et Méthodologie. Mode d'emploi complet : `docs/GUIDE_INTERFACE.md`.

En ligne de commande :

```powershell
docker compose exec rag python scripts/rag_demo.py --question "How old was screenwriter Debra Hill when she died?" --llm qwen2.5:3b-instruct --strategie bm25
```

---

## Organisation du dépôt

```
├── app/                     Interface Streamlit (streamlit_app.py, donnees.py, graphiques.py)
├── config.yaml              Paramètres : modèles, préfixes, seed, LLM
├── data/
│   ├── raw/                 Données Kaggle brutes (non versionnées)
│   ├── processed/           Corpus, passages, statistiques (non versionnés, reconstruits)
│   └── eval/                Jeux de questions : principal (50) et confirmation (15)
├── docs/                    DATASHEET.md (jeu de données), GUIDE_INTERFACE.md
├── indexes/                 Vecteurs et index FAISS (non versionnés, reconstruits)
├── notebooks/               01_preparation_donnees.ipynb (EDA, nettoyage, découpage)
├── results/                 Tous les résultats chiffrés (CSV / JSONL)
├── scripts/                 Une étape = un script (voir tableau ci-dessous)
├── src/rag.py               Pipeline RAG : recherche, contexte, prompt, Ollama, contrôles
├── Dockerfile, docker-compose*.yml, requirements*.txt
└── README.md
```

| Étape | Script(s) |
|---|---|
| Inspection et préparation des données | `inspect_raw.py`, `inspect_text.py`, `build_corpus.py` |
| Découpage | `chunk_corpus.py` |
| Jeux de questions | `preparer_questions.py`, `valider_questions.py`, `preparer_confirmation.py`, `valider_confirmation.py`, `chercher_mots.py` |
| Baseline | `baseline_bm25.py` |
| Embeddings | `inspecter_modeles.py`, `encoder_chunks.py`, `retrieval_dense.py` |
| Hybride, reranking, choix | `retrieval_hybride.py`, `afficher_comparaisons.py`, `choisir_retrieval.py`, `evaluer_confirmation.py` |
| Index vectoriel | `construire_index.py` |
| Génération | `rag_demo.py`, `generer_reponses.py`, `recalculer_controles.py` |
| Évaluation de la génération | `juger_reponses.py`, `rejuger_exactitude.py`, `preparer_annotation.py`, `evaluer_generation.py`, `diagnostic_juge.py` |
| Latences et ressources | `mesurer_latences.py` |
| Reconstruction | `reconstruire.py` |

---

## Méthodologie d'évaluation

- **Recherche** : Recall@5, Precision@5, MRR@10 et nDCG@5 au niveau de l'article ; intervalles
  de confiance bootstrap (10 000 tirages) ; comparaisons appariées sur les mêmes questions.
- **Hypothèses et règle de choix écrites avant les résultats** ; jeu de confirmation mis de côté.
- **Génération** : contrôles automatiques (refus, citations inventées, réponses sans citation) ;
  juge LLM sur l'exactitude et la fidélité, validé par l'accord (kappa de Cohen) avec un
  échantillon stratifié de 40 réponses annoté à l'aveugle.
- **Latences** : mesure contrôlée (échauffement exclu, 10 questions × 5 répétitions, GPU vérifié).

## Limites

- Questions de test rédigées par un seul auteur, également concepteur du système : biais
  probable en faveur de BM25 et effet plafond sur la recherche.
- Petits échantillons (42 + 15 questions pour la recherche, 57 questions répondables par
  système pour la génération) : intervalles de confiance larges, non corrigés pour les
  comparaisons multiples.
- Juge LLM de 3B d'accord modéré, validé contre une annotation produite par un LLM et non
  par un humain.
- Corpus modeste (1 440 articles), en anglais, sans titres, texte en minuscules ; le système
  retenu ne traite pas les questions en français.
- Mesures réalisées sur une seule machine (GTX 1650, 4 Go de VRAM).

## Données

Compétition Kaggle *BBC News Classification* (`learn-ai-bbc`), fichier `BBC News Train.csv`.
Les données ne sont pas redistribuées dans ce dépôt ; elles sont téléchargées par
`scripts/reconstruire.py`. Description complète dans `docs/DATASHEET.md`.
