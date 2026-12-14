# Étape 7 : l'évaluation, ce qu'il faut savoir expliquer

## Le jeu de cas (54 cas, `data/eval/cases.json`)
| Catégorie | Cas | Réponse attendue | Ce qu'on teste |
|---|---|---|---|
| market | 8 | market | Choc de marché |
| sector, outage indice sectoriel | 9 | sector | Choc sectoriel, avec repli sur les pairs si l'indice est en panne |
| issuer, mixed | 12 | issuer | News émetteur (avec ou sans baisse du marché le même jour) |
| issuer_subtle | 4 | issuer | News importante **sans mots-clés évidents** (auditeur qui refuse de certifier, perte d'un procès de brevet, rachat en discussion) |
| keyword_trap | 4 | unexplained | News **sans rapport mais avec des mots-clés** (« cuts the ribbon » = inaugurer, « raises funds for charity » = collecte caritative) |
| misleading_news | 3 | unexplained | News ancienne, déjà dans le prix, ou publiée après la clôture (look-ahead) |
| unexplained | 3 | unexplained | Gros mouvement sans aucune news |
| news outage | 2 | unexplained | Source de news en panne : le système doit le dire, pas inventer |
| data quality (6 types) | 9 | data_quality | Erreurs de prix injectées |

Le découpage dev/test est stratifié par catégorie. On règle les prompts et les seuils sur **dev**, et on rapporte les chiffres finaux sur **test**.

## Les métriques (`scripts/evaluate.py`)
- Accuracy et macro-F1 sur la cause principale, accuracy par catégorie, matrice de confusion.
- **false_cause_rate** : la part des cas où le système affirme une **mauvaise** cause. C'est pire que de dire « inexpliqué » à tort, et c'est la métrique métier clé.
- **grounding_pass_rate** : la part des brouillons qui passent le contrôle d'ancrage. **llm_draft_accepted_rate** : la part des brouillons du LLM acceptés sans repli sur les règles.
- **degraded_reported_rate** : la part des cas avec une source en panne où la panne est bien signalée.
- Latence (médiane, p95), tokens, coût total, temps total.

## Résultat de la baseline (règles seules, les 54 cas)
- Accuracy 87 %, macro-F1 0,90, mauvaise cause affirmée dans 5,6 % des cas.
- Les 8 erreurs sont exactement les cas sémantiques. Elle rate 4 news subtiles sur 4 et tombe dans 3 pièges à mots-clés sur 4.
- C'est l'hypothèse à vérifier avec Gemini : comprendre le langage doit corriger ces cas, sans dégrader le reste.
