# Étape 4 : les agents LangGraph, ce qu'il faut savoir expliquer

## Le graphe (`src/mma/agents/graph.py`)
1. **quality_gate** appelle `price_quality` et `vendor_quotes`. Si le prix est faux, le dossier part chez **data_quality_agent**, qui ne fait aucun appel LLM : on ne demande pas à un LLM d'« expliquer » un prix faux, et ça économise du coût.
2. Sinon, un **routage conditionnel** lance en parallèle **market_agent** et **sector_agent**. Il lance aussi **issuer_agent**, mais seulement si |z anormal| ≥ 2. En dessous, le mouvement est déjà expliqué par les facteurs, donc on économise un appel LLM.
3. **synthesize** : Gemini compare les hypothèses et rédige un brouillon structuré (Pydantic) : cause, preuves citées, résumé, incertitude.
4. **validate** : le contrôle d'ancrage vérifie trois choses. Chaque nombre du texte doit exister dans un résultat d'outil. Chaque preuve citée doit exister. La cause doit être soutenue par le bon type de preuve (« issuer » exige une news émetteur pertinente publiée dans la fenêtre).
5. Si le brouillon est rejeté, Gemini reçoit la liste des problèmes et réessaie une fois. Après deux rejets, les règles déterministes prennent le relais et le rapport est marqué « décidé par les règles ».
6. Chaque rapport sort avec le statut « pending review ». La relecture humaine se fera dans Streamlit (étape 5).

## L'état partagé
`InvestigationState` est un TypedDict. Les listes (preuves, traces, erreurs) et les compteurs (appels d'outils, tokens, coût) sont fusionnés par des *reducers*. C'est ce qui permet aux trois agents d'écrire en parallèle sans s'écraser.

## Les 4 skills réutilisables (`src/mma/skills/`)
| Skill | LLM ? | Rôle |
|---|---|---|
| quantitative_attribution | non | Calcule la part du mouvement expliquée par le marché, le secteur et l'émetteur |
| news_assessment | oui (repli : mots-clés) | Dit si une news peut expliquer le mouvement (fenêtre, sens, importance) |
| explanation_synthesis | oui (repli : règles = baseline) | Compare les hypothèses et rédige l'explication |
| grounding_check | non | Vérifie les nombres, les citations et la cohérence de la cause |

## La robustesse
- **Outils validés** : schémas Pydantic, et un ticker ou une date invalide renvoie une erreur propre.
- **Pas de look-ahead** : les news publiées après la clôture ne sont jamais renvoyées. Les news anciennes sont marquées `in_window=false`.
- **Pannes de source** : elles sont enregistrées comme des preuves de type « error » et signalées dans le rapport. Si l'indice sectoriel tombe, on se rabat sur les actions pairs du secteur.
- **Limites** (`config.py`) : 12 appels d'outils et 4 appels LLM par dossier, 2 brouillons maximum, `recursion_limit` à 30, et 12 dossiers par jour au maximum.
- **Échec du LLM** (quota, timeout, JSON invalide) : on bascule sur les règles, sans jamais planter.

## Les modes LLM (`MMA_LLM_MODE` dans `.env`)
- `live` : appelle Gemini et enregistre chaque réponse dans `data/replay/llm_cache.json`.
- `replay` : rejoue les réponses enregistrées, sans clé ni réseau. C'est la « offline replay » demandée pour la démo.
- `off` : les règles seules. C'est la **baseline** de l'évaluation.

## Résultat actuel
La baseline (mode `off`) trouve la bonne cause sur les 46 cas. Ça veut dire que les cas actuels sont trop faciles pour montrer l'intérêt du LLM. À l'étape 7, j'ajouterai des cas plus subtils : des news ambiguës, des pièges à mots-clés comme « cuts the ribbon » (« inaugure »), et des rumeurs. C'est là que le LLM doit faire mieux que les mots-clés.
