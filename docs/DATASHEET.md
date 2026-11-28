# Datasheet : corpus BBC News (projet RAG)

## 1. Source
- Compétition Kaggle « BBC News Classification » (identifiant `learn-ai-bbc`), https://www.kaggle.com/competitions/learn-ai-bbc
- Fichier utilisé : `BBC News Train.csv`.
- SHA-256 du fichier source : [COLLER LA VALEUR]
- Date de téléchargement : [DATE]
- Origine éditoriale (BBC, période, auteurs du corpus d'origine) : À VÉRIFIER sur la page Kaggle.

## 2. Licence et conditions d'utilisation
- NON VÉRIFIÉES à ce jour : texte de la page « Rules » de la compétition à recopier.
- Usage prévu : projet académique (Master 2), sans redistribution des données (elles sont exclues du dépôt Git).

## 3. Composition (mesurée)
| Élément | Valeur |
|---|---|
| Articles dans le fichier Train | 1 490 (colonnes ArticleId, Text, Category ; aucune valeur manquante) |
| Doublons exacts | 50 paires, toutes de même catégorie |
| Articles après déduplication | 1 440 |
| Catégories | sport 342, business 335, politics 266, entertainment 263, tech 234 |
| Longueur (avant déduplication) | moyenne 385 mots, médiane 337, min 90, max 3 345 ; 15 articles > 1 000 mots |

Fichiers non utilisés : `BBC News Test.csv` (735 articles sans catégorie, dont 36 textes déjà dans Train et 13 doublons internes) ; `BBC News Sample Solution.csv` (exemple de soumission, exactement 147 articles par catégorie, jugé non fiable comme vérité terrain).

## 4. Caractéristiques du texte (mesurées sur 1 490 textes)
Aucune majuscule, aucune apostrophe (« europe s »), aucun retour à la ligne ; points présents (y compris dans les décimaux : « 95.5 ») ; 435 textes contiennent « £ ». Pas de colonne titre : le titre semble collé au début du texte (observé sur quelques articles).

## 5. Prétraitement (scripts/build_corpus.py)
Réduction des espaces multiples ; suppression des doublons exacts (on garde le plus petit ArticleId) ; journal des suppressions dans `data/processed/duplicates_removed.csv` ; identifiant `doc_id = bbc_<ArticleId>`.

## 6. Limites et biais
- 1 440 documents : modeste face à « de grandes collections documentaires ».
- Texte normalisé, sans titre : traçabilité et lisibilité des citations limitées.
- Une seule source, en anglais, 5 catégories, articles d'une période restreinte.
- Étiquettes fournies par la compétition, non vérifiées par nous.

## 7. Reproductibilité
`docker compose exec rag python scripts/build_corpus.py` ; les deux machines doivent obtenir le même SHA-256 et les mêmes comptes.