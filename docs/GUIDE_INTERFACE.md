# Guide de l'interface Streamlit : Assistant documentaire BBC News

Ce guide explique comment lancer, utiliser et présenter l'interface du projet RAG
(Projet 7, Master 2 Data Science). L'interface appelle exactement le même module que
l'évaluation (`src/rag.py`) : ce qui est montré est ce qui a été mesuré.

---

## 1. Lancer et arrêter l'interface

**Prérequis** : Docker Desktop lancé (icône de la baleine stable), puis les conteneurs démarrés.

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
docker compose exec rag streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

Ouvrir ensuite **http://localhost:8501** dans le navigateur.

| Action | Commande ou geste |
|---|---|
| Arrêter l'interface | **Ctrl+C** dans le terminal où elle tourne |
| « Port 8501 is not available » | Une ancienne interface tourne encore : `docker compose restart rag`, puis relancer |
| Page affichant une ancienne version | Appuyer sur **F5** dans le navigateur |

Fichiers de l'interface : `app/streamlit_app.py` (pages), `app/donnees.py` (lecture des
résultats), `app/graphiques.py` (graphiques). Aucun calcul d'évaluation n'est refait par
l'interface : elle lit les fichiers de `results/` et `data/`.

---

## 2. La barre latérale (à gauche)

| Réglage | Rôle | Valeur conseillée |
|---|---|---|
| **Résultats de la machine** | Choisit les fichiers de résultats affichés (`results/*_<machine>.csv`) | `marouen` |
| **Modèle de langage** | LLM qui rédige la réponse | Qwen 2.5 3B (entièrement sur GPU, plus rapide) |
| **Comparer les deux stratégies** | Lance les deux stratégies sur la même question, côte à côte | Activé pour la démonstration |
| **Stratégie de recherche** | BM25 (système retenu) ou RRF + reranking (approche avancée) | BM25 |
| **Filtrer par catégorie** | Restreint la recherche à business, entertainment, politics, sport ou tech | Toutes |
| **Passages envoyés au LLM** | Nombre de passages dans le contexte | 5 (valeur évaluée) |

**État du système** (bas de la barre latérale) :

- « Ollama connecté » : le service des LLM répond ;
- « En mémoire : … · X % sur GPU » : modèle chargé et part sur la carte graphique.
  Qwen doit être proche de 100 %, Llama est partagé entre CPU et GPU. **0 % pour un modèle
  chargé signifie que le GPU est perdu** : `docker compose restart ollama`.

---

## 3. Onglet 💬 Assistant

1. Saisir une question **en anglais** (le corpus est en anglais), ou choisir un exemple du
   jeu de test (le type est indiqué entre crochets : factuelle, multi_doc, ambigue, hors_corpus).
2. Cliquer sur **🔍 Répondre**.

### Lire le statut de la réponse

| Statut | Signification |
|---|---|
| ✅ Réponse sourcée | Réponse avec au moins une citation présente dans le contexte |
| ⛔ Information absente des documents | Le LLM a refusé : attendu pour une question hors corpus |
| ⚠️ Réponse sans citation | Le LLM n'a cité aucune source : vérifier dans les passages |
| 🚨 Réponse avec citation inventée | Un identifiant cité n'est pas dans le contexte |
| ℹ️ Réserve | Réponse suivie d'une phrase de réserve : elle peut être incomplète |

### Les indicateurs

| Indicateur | Lecture |
|---|---|
| Recherche (ms) | Temps pour retrouver les passages (BM25 : dizaines de ms ; RRF + reranking : centaines de ms) |
| Génération (s) | Temps de rédaction par le LLM (plusieurs secondes) |
| Débit (tok/s) | Vitesse d'écriture du LLM ; une valeur très basse signale un GPU perdu |
| Articles distincts | Nombre d'articles différents parmi les passages (plusieurs passages peuvent venir du même article) |
| Citations | Nombre d'articles cités dans la réponse |

### Les passages

- **📄 Passages** : chaque passage indique son rang, son article (`bbc_…`), sa catégorie et son score.
  ✅ = article cité par la réponse. Les mots de la question sont **en gras** dans le texte :
  on vérifie ainsi d'un coup d'œil si la réponse est bien écrite dans le passage.
- **📊 Scores** : score de pertinence de chaque passage. Attention : le score BM25 et le score
  du reranker n'ont pas la même échelle ; ne pas les comparer entre stratégies.

### Mode comparaison

Avec « Comparer les deux stratégies », les deux réponses s'affichent côte à côte, suivies d'une
ligne de synthèse : articles communs aux deux contextes, recouvrement (Jaccard) et articles
propres à chaque stratégie. La première question en RRF + reranking est plus lente
(chargement unique de BGE et du reranker).

---

## 4. Onglet 📚 Corpus

- Indicateurs : articles retenus (1 440), articles bruts (1 490), doublons retirés (50),
  catégories (5), longueur médiane (337 mots).
- Graphiques : articles par catégorie, distribution des longueurs, nombre de passages par
  stratégie de découpage, avec le tableau détaillé.
- Pied de page : source Kaggle et début de l'empreinte SHA-256 du fichier brut (reproductibilité).

---

## 5. Onglet 🔎 Recherche

| Section | Ce qu'elle montre | Comment la lire |
|---|---|---|
| Baseline BM25 | Recall@5, MRR@10, nDCG@5, latence | Référence de toutes les comparaisons |
| Modèles d'embeddings | MRR@10 de chaque modèle avec son intervalle de confiance à 95 % ; ligne pointillée = BM25 | Un intervalle qui chevauche la ligne : écart **non démontré** |
| Troncature | Part des passages coupés par chaque modèle | Le modèle multilingue paraphrase coupe 58 à 87 % des passages (limite de 128 tokens) |
| Hybride et reranking | MRR et latence des 6 variantes | Bleu = retenu, orange = approche avancée, gris = autres variantes |
| Décision | Stratégie choisie par la règle fixée à l'avance | BM25 dans toutes les configurations |
| Jeu de confirmation | MRR des 6 variantes sur 15 questions paraphrasées | Test indépendant, aucun réglage fait dessus |
| Index FAISS | Exact, HNSW, filtre par catégorie | HNSW : même qualité, plus rapide ; gain négligeable à cette taille |

Les menus déroulants permettent de changer de découpage ou de modèle d'embedding.

---

## 6. Onglet 🧪 Génération

- **Version du juge** : v2 (prompt révisé une seule fois après diagnostic) ou v1 (original).
- **Indicateurs** : réponses générées, citations inventées, questions hors corpus refusées,
  kappa du juge (exactitude et fidélité).
- **Avertissement** : le juge (Qwen 3B) n'a qu'un accord modéré avec la référence, elle-même
  produite par un LLM (Claude) et non par un humain. Les niveaux absolus d'exactitude sont
  indicatifs ; les **refus**, mesurés par une règle fixe, sont fiables.

| Graphique | Lecture |
|---|---|
| Issue des réponses | Répartition correct / partiel / incorrect / refus à tort par système |
| Refus à tort | Questions répondables refusées (résultat robuste, indépendant du juge) |
| Score d'exactitude | Moyenne et intervalle de confiance (correct = 1, partiel = 0,5) |
| Comparaisons appariées | Écart entre deux systèmes sur les mêmes questions ; traverser 0 = non démontré |
| Temps de génération | Distribution par LLM (en partie mesurée pendant une perte du GPU : voir étape 17) |
| Fiabilité du juge | Accord brut et kappa, globalement et par LLM évalué |

---

## 7. Onglet 🕘 Session

Historique des questions posées depuis l'ouverture de la page : heure, LLM, stratégie,
catégorie, issue, nombre de citations, temps. Bouton **⬇️ Exporter l'historique (CSV)**
pour joindre des exemples au rapport. L'historique est effacé à la fermeture de la page.

---

## 8. Onglet ℹ️ Méthodologie

Schéma du pipeline (système retenu en bleu, approche avancée en orange), paramètres figés
(corpus, découpage, modèles, RRF, contexte, LLM) et limites de l'étude.

---

## 9. Scénario de démonstration pour la soutenance (environ 5 minutes)

1. **Onglet Méthodologie** (30 s) : présenter le pipeline et les deux stratégies.
2. **Assistant, question factuelle** : *How old was screenwriter Debra Hill when she died?*
   → réponse sourcée `bbc_30`, montrer le passage cité et les mots en gras.
3. **Assistant, question hors corpus** (choisir un exemple `[hors_corpus]`) → refus : le
   système ne fabrique pas de réponse.
4. **Mode comparaison** sur une question : montrer les deux contextes, le recouvrement et
   les temps (BM25 nettement plus rapide).
5. **Onglet Recherche** : BM25 très fort, la décision fixée à l'avance, le jeu de confirmation.
6. **Onglet Génération** : 0 citation inventée, refus à tort plus fréquents avec
   RRF + reranking, et la limite du juge.

**Plan B si la démonstration échoue** (GPU perdu, PC lent) : préparer à l'avance des
captures d'écran de chaque étape et l'export CSV de l'historique ; les onglets Corpus,
Recherche et Génération fonctionnent même sans Ollama, car ils lisent des fichiers.

---

## 10. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| « Ollama injoignable » | Conteneur `ollama` arrêté | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d` |
| Génération très lente, débit très bas, 0 % sur GPU | GPU perdu (WSL2) | `docker compose restart ollama` |
| « Résultat non disponible : results/… » | Le script de l'étape correspondante n'a pas été lancé sur cette machine | Lancer le script indiqué, ou choisir une autre machine |
| `ModuleNotFoundError: src` | `src/__init__.py` absent | Créer ce fichier vide |
| « Port 8501 is not available » | Ancienne interface encore active | `docker compose restart rag` |

---

## 11. Limites de l'interface

- Questions en anglais uniquement (le système retenu, BM25, échoue en français).
- Plusieurs secondes de génération par réponse ; application locale, un seul utilisateur.
- Les temps affichés dépendent de la machine (GTX 1650, 4 Go de VRAM).
