# Phase 11 Intégration, sécurité, déploiement local et robustesse

## 1. Déploiement local : `lancer.sh`

| Commande | Effet | Adresse |
|---|---|---|
| `./lancer.sh` | compile l'interface, démarre **un seul serveur** (l'API sert aussi l'interface) | http://localhost:8000 |
| `./lancer.sh dev` | API + serveur Vite (rechargement à chaud pour modifier l'interface) | http://localhost:5173 |
| `API_PORT=8001 VITE_PORT=5174 ./lancer.sh` | mêmes modes sur d'autres ports | |

Le script vérifie l'environnement Python, le modèle, `npm` et la **disponibilité des ports** (il indique le
processus qui occupe un port, au lieu de l'erreur `address already in use`), installe les dépendances de
l'interface au premier lancement, attend que l'API réponde, puis affiche l'adresse. **Ctrl+C arrête tout.**

Pour servir l'interface et l'API sur une même adresse, les points d'accès sont désormais disponibles à la racine
(`/health`, `/predict`…) **et** sous `/api` (chemins utilisés par l'interface) ; l'interface compilée
(`frontend/dist`) est servie sur `/` quand elle existe.

Vérifications : modes production et développement démarrés, page d'accueil (HTTP 200), proxy Vite → API,
prédiction via `/api/predict`, refus si le port est occupé, et 0 port encore ouvert après Ctrl+C dans les deux modes.

## 2. Sécurité

| Mesure | Détail |
|---|---|
| Taille des requêtes | corps > 12 Mo refusé (413) **avant** lecture ; corps sans `Content-Length` refusé (411). Pydantic ne borne les textes qu'après lecture du corps : sans cette barrière, un client pourrait saturer la mémoire. |
| Validation | textes de 1 à 20 000 caractères, lots de 1 à 100 (422) phase 9 |
| En-têtes | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Content-Security-Policy` stricte (`default-src 'self'`) sauf sur `/docs` (Swagger charge ses scripts depuis un CDN) |
| CORS | origines de l'interface de développement uniquement phase 9 |
| Réseau | écoute sur `127.0.0.1` uniquement |
| Données | aucun texte enregistré ni journalisé |
| Dépendances Python | `pip-audit` sur `requirements.txt` : **aucune vulnérabilité connue** |
| Dépendances JavaScript | `npm audit` : Vite 6.3.5 présentait des failles du **serveur de développement** (lecture de fichiers, contournement de `server.fs`). Mise à jour en **6.4.4** (corrige toutes les failles listées, ≤ 6.4.3) plutôt qu'en 6.4.5, publiée la veille. Après mise à jour : **0 vulnérabilité**. L'interface compilée n'était pas concernée. |

Non traité (hors du cadre d'un usage local) : authentification, limitation du débit, HTTPS. À ajouter avant
toute mise en ligne.

## 3. Tests

| Fichier | Tests | Contenu |
|---|---|---|
| `test_features.py` | 2 | n-grammes BPE, sérialisation du vectoriseur |
| `test_predictor.py` | 4 | format de sortie, textes courts, ordre des lots, explication |
| `test_api.py` | 18 | points d'accès, validation, CORS, préfixe `/api`, 413 / 411, en-têtes de sécurité, interface servie |
| `test_integration.py` | 3 | **vrai serveur** uvicorn : parcours complet, 10 requêtes simultanées (résultats identiques), ressources de l'interface, arrêt propre |
| **Total** | **27** | tous réussis (`.venv/bin/python -m pytest -q tests`) |

## 4. Robustesse : peut-on tromper le détecteur ?

### Protocole (`scripts/phase11_robustesse.py`)
500 textes IA et 500 textes humains du jeu de test (graine 42), détecteur final, seuil 0,54. Chaque
transformation est appliquée aux textes IA (le détecteur les voit-il encore ?) et aux textes humains
(sont-ils accusés à tort ?). Transformations automatiques et reproductibles :

| Transformation | Ce qu'elle fait | Mots modifiés (textes IA) |
|---|---|---|
| Fautes de frappe x % | x % des mots reçoivent une erreur (inversion, suppression, doublement, remplacement de lettre) | 2 % à 17 % |
| Fautes d'élève | `don't`→`dont`, `it's`→`its`, `a lot`→`alot`, `would have`→`would of`, `I`→`i`, `their`→`there`, `because`→`becuase`… et une virgule sur deux supprimée | 6,0 % |
| Sans connecteurs | suppression de « Additionally, », « Furthermore, », « In conclusion, »… en début de phrase (2,9 par texte IA en moyenne) | 2,0 % |
| Texte mélangé | début d'un essai humain + fin d'un essai IA **sur le même sujet**, part IA de 0 à 100 % | |

### Résultats

| Condition | Textes IA détectés | Humains accusés à tort | ROC-AUC |
|---|---|---|---|
| Original | 99,4 % | 0,0 % | 0,9990 |
| Fautes de frappe 2 % | 99,0 % | 0,0 % | 0,9990 |
| Fautes de frappe 5 % | 99,2 % | 0,2 % | 0,9991 |
| Fautes de frappe 10 % | 98,8 % | 0,0 % | 0,9988 |
| Fautes de frappe 20 % | 96,2 % | 0,0 % | 0,9989 |
| Fautes d'élève | 98,4 % | 0,0 % | 0,9983 |
| Sans connecteurs | 98,6 % | 0,0 % | 0,9990 |
| Fautes d'élève + sans connecteurs | 97,4 % | 0,0 % | 0,9985 |

| Part du texte écrite par l'IA | 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| Textes classés IA | 0 % | 29 % | 70 % | 92 % | 99 % |
| P(IA) médiane | 0,000 | 0,058 | 0,953 | 1,000 | 1,000 |

Figure : `reports/figures/phase11_robustesse.png`.

### Analyse
1. **Les modifications de surface ne suffisent pas à tromper le détecteur.** Même 20 % de mots abîmés ne font
   baisser la détection que de 99,4 % à 96,2 %. Explication : la décision repose sur des centaines de
   n-grammes de 3 à 5 tokens répartis dans tout le texte ; une faute ne détruit que les n-grammes qui la
   contiennent, les autres restent intacts.
2. **Les connecteurs typiques des LLM, bien visibles dans l'explication (phase 10), ne sont pas indispensables** :
   les supprimer ne fait perdre que 0,8 point. L'explication montre les n-grammes les plus influents, pas les
   seuls utilisés.
3. **Les mêmes modifications n'accusent pas les humains** (0 à 0,2 % de faux positifs) : le détecteur ne confond
   pas « fautes » et « humain » dans le sens inverse.
4. **Textes mélangés** : le score suit la part écrite par l'IA, avec une bascule autour de 35–40 % de texte IA.
   Un texte écrit à 25 % par une IA est classé IA une fois sur trois ; à 50 %, sept fois sur dix. Le détecteur
   ne localise pas les passages générés : il donne un score global.
5. **Limites de l'expérience** : les transformations sont mécaniques. Une **paraphrase par un autre LLM** ou une
   réécriture humaine, qui modifient la structure des phrases, sont des attaques bien plus fortes, documentées
   dans la littérature, que nous n'avons pas pu tester faute de modèle génératif local. Les phases 7 (Llama non vu :
   70 % détectés) et 7b (textes courts) restent les faiblesses mesurées les plus importantes.
