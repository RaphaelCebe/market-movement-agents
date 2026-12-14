# Résultats de l'évaluation (14 décembre 2026)

Modèle : `gemini-3.1-flash-lite`, température 0. Le système a été réglé sur **dev** (30 cas) ; les chiffres officiels sont mesurés sur **test** (24 cas jamais utilisés pour le réglage).

## Chiffres officiels (test, 24 cas)
| Métrique | Baseline (règles, sans LLM) | Gemini |
|---|---|---|
| Accuracy | 87,5 % (21/24) | **100 %** (24/24) |
| Macro-F1 | 0,91 | **1,00** |
| Mauvaise cause affirmée (false_cause_rate) | 4,2 % (1 cas) | **0 %** |
| News émetteur subtiles | 0/2 | 2/2 |
| Pièges à mots-clés | 1/2 | 2/2 |
| Sources en panne signalées | 100 % | 100 % |
| Premier brouillon accepté par le contrôle | n/a | 100 % |
| Appels LLM / coût total | 0 / 0 $ | 33 / 0,018 $ (équivalent tarif payant) |
| Latence médiane par dossier | 0,02 s | 8,5 s |

Les 3 erreurs de la baseline sont exactement les cas sémantiques : elle rate les 2 news subtiles (« inexpliqué » au lieu d'« émetteur ») et tombe dans un piège à mots-clés (« émetteur » au lieu d'« inexpliqué », la seule mauvaise cause affirmée).

## Ce qu'a montré le réglage sur dev
- Dev : 30/30 pour Gemini, contre 26/30 pour la baseline.
- Le contrôle d'ancrage a rejeté 13 premiers brouillons sur 24 :
  - **2 vraies hallucinations rattrapées.** La source de news était en panne, Gemini a quand même affirmé une cause « émetteur » sans preuve. Le contrôle a refusé, et Gemini a corrigé en « inexpliqué » avec la panne signalée. C'est **le cas d'échec à montrer dans la démo**.
  - **10 faux positifs du contrôle** : Gemini écrivait les dates en toutes lettres (« January 2, 2025 »), et « 2 » et « 2025 » étaient pris pour des chiffres inventés. Correction : les nombres des horodatages des preuves sont autorisés, et le prompt impose le format AAAA-MM-JJ. Sur test, 100 % des premiers brouillons passent.
- Deux bugs trouvés grâce à l'évaluation : un accès concurrent à SQLite par les agents parallèles (corrigé par un verrou), et un prompt non déterministe à cause de l'ordre d'arrivée des agents, qui cassait le mode replay (corrigé en triant les preuves, avec un test).

## Limites (à écrire honnêtement dans le rapport)
- **Données synthétiques** : les news sont courtes et propres. De vraies dépêches seraient plus ambiguës.
- **Jeu de test petit** (24 cas) : 100 % ne veut pas dire « parfait ». Avec 24 cas, l'intervalle de confiance à 95 % sur l'accuracy descend à environ 86 %.
- **Le contrôle vérifie les chiffres et les citations, pas le sens.** Gemini a déjà cité une bonne nouvelle macro pour expliquer une baisse (vu le 3 décembre). Une piste : un contrôle de cohérence du signe entre la news et le mouvement.
- **Saturation** : les deux systèmes atteignent 100 % sur les cas faciles. Pour mieux discriminer, il faudrait des cas plus durs : plusieurs news contradictoires, de vraies rumeurs, des mouvements moyens.
- **Coût et latence** : environ 0,0007 $ et 8,5 s par dossier, principalement à cause de la limite de requêtes du niveau gratuit (0,2 requête/s).
