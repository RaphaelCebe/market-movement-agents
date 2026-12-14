# Étapes 1 à 3 : ce qui a été fait et pourquoi (à savoir expliquer en entretien)

## 1. Les données
- **Synthétiques mais réalistes.** L'énoncé dit que l'accès aux données est un risque. Avec un générateur, je connais la vraie cause de chaque mouvement, donc l'évaluation a une vraie vérité terrain. Je peux aussi injecter des erreurs de données et des pannes de sources, ce qui est exigé.
- **Modèle à facteurs.** Le rendement d'une action vaut bêta × rendement du secteur, plus un bruit propre à l'action. Le rendement du secteur vaut bêta secteur × rendement du marché, plus un facteur sectoriel. Un choc de marché fait donc bouger tout le monde, un choc sectoriel fait bouger 4 actions, et un choc émetteur n'en fait bouger qu'une.
- **SQLite figé.** Le fichier `snapshot.db` contient les positions, les prix de deux fournisseurs (vendor_a = principal, vendor_b = référence), les indices, les news horodatées, les splits et les pannes simulées. On peut rejouer n'importe quelle journée à l'identique.
- **Vérité terrain hors de la base.** Le fichier `data/eval/cases.json` contient 46 cas : 8 marché, 9 secteur, 12 émetteur, 9 erreurs de données et 8 « inexpliqué ». Les agents ne peuvent donc pas tricher. Le découpage dev/test est stratifié par catégorie.
- **Pièges volontaires.** Une news ancienne déjà intégrée dans le prix, un article publié le lendemain (biais de look-ahead), et une news émetteur réelle mais avec la source en panne. Dans les trois cas, la bonne réponse est « inexpliqué ».

## 2. La détection, sans LLM
- **Décomposition.** Sur les 120 jours précédents, je régresse le rendement de l'action sur le marché et sur la partie du secteur non expliquée par le marché. Le jour J, j'obtiens rendement = contribution marché + contribution secteur + rendement anormal.
- **Sigma robuste.** J'utilise 1,4826 × MAD au lieu de l'écart-type, pour que les chocs passés ne gonflent pas la volatilité.
- **Règle d'alerte.** Une action est signalée si |rendement| ≥ 2 % et que |z brut| ≥ 3 ou |z anormal| ≥ 3.
- **Historique d'estimation nettoyé.** Je n'utilise que des prix confirmés par le second fournisseur, ajustés des splits, sans prix figés. Aucune donnée postérieure à J n'est utilisée (testé).

## 3. Le contrôle qualité, avant toute explication
Ces contrôles sont exécutés avant toute explication. Le système repère :
- les prix manquants ;
- les doublons contradictoires ;
- les prix ≤ 0 ;
- les flux figés (volume nul) ;
- l'écart > 1 % entre fournisseurs, le jour J et la veille ;
- le décalage de virgule (×10, ÷10) ;
- un split non ajusté.

Le principe : un prix faux ne doit jamais être « expliqué » par une news.

## Résultats de la détection seule (`scripts/eval_detection.py`)
- 45 cas sur 46 sont détectés. Le cas manqué est la 2e action d'un choc sectoriel, qui a peu bougé.
- Le routage vers « erreur de données » est correct dans 45 cas sur 45.
- Il y a 22 alertes hors événements injectés, sur environ 3 760 couples action-jour (0,6 %). C'est le bruit normal d'un seuil à 3 sigma : les agents devront conclure « inexpliqué / bruit ». C'est une limite à mentionner dans le rapport.
