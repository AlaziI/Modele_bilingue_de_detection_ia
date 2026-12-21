# Phase 9 API FastAPI

## Objectif
Exposer le détecteur final (phase 8) sous forme de service web, utilisable par l'interface React (phase 10)
ou par tout autre programme.

## Architecture

```
api/
├── config.py    paramètres (chemin du modèle, CORS, limites) modifiables par variables d'environnement
├── schemas.py   schémas Pydantic des requêtes et réponses (validation automatique)
└── main.py      application FastAPI et points d'accès
```

- Le détecteur est chargé **une seule fois** au démarrage (`lifespan`), en ~1 à 3 s, puis gardé en mémoire (~0,5 Go).
- Les points d'accès sont des fonctions synchrones : FastAPI les exécute dans un pool de threads, le calcul
  (CPU) ne bloque pas le serveur.
- Si le modèle est absent, l'API démarre quand même : `/health` renvoie `modele_absent` et les prédictions
  renvoient une erreur 503 explicite.

## Points d'accès

| Méthode | Chemin | Entrée | Sortie |
|---|---|---|---|
| GET | `/health` | | statut, version du modèle, seuil (0,54), seuils de longueur (50 / 200 mots), performances sur le test |
| POST | `/predict` | `{"texte": "...", "expliquer": false}` | `probabilite_ia`, `label` (IA / Humain / Trop court), `fiable`, `n_mots`, probabilités des 4 modèles, explication (option) |
| POST | `/predict/batch` | `{"textes": ["...", "..."]}` (1 à 100) | liste des résultats dans le même ordre + durée de calcul |
| GET | `/docs` | | documentation interactive (Swagger), générée automatiquement |

Exemple de réponse de `/predict` (essai GPT-4 du jeu de test) :

```json
{
  "probabilite_ia": 1.0,
  "label": "IA",
  "fiable": true,
  "n_mots": 465,
  "modeles": {"mnb": 0.999, "sgd": 0.87, "lgb": 0.999, "cat": 0.989},
  "explication": {
    "vers_ia": [{"ngramme": "'s important to", "contribution": 0.0..}, {"ngramme": "it's important", ...}],
    "vers_humain": [...]
  }
}
```

## Sécurité et robustesse
- **Validation des entrées** (Pydantic, erreur 422) : texte non vide, au plus 20 000 caractères (~3 500 mots) ;
  lot de 1 à 100 textes. Ces limites bornent le temps de calcul et la mémoire par requête.
- **CORS** : seules les origines de l'interface en développement (`http://localhost:5173`) sont autorisées
  à appeler l'API depuis un navigateur ; méthodes GET/POST uniquement.
- **Aucune donnée conservée** : les textes ne sont ni enregistrés ni journalisés. Une base PostgreSQL ne sera
  ajoutée que si l'historique des analyses s'avère nécessaire.
- Le serveur écoute sur `127.0.0.1` (machine locale uniquement).

## Tests (`tests/test_api.py`, 13 tests)
`/health`, prédiction simple, avec explication, texte trop court, lot (ordre conservé), 4 cas d'entrée invalide
pour `/predict`, 3 pour `/predict/batch`, autorisation CORS (origine autorisée / refusée).
Total du projet : **19 tests, tous réussis**.

## Vérification sur le serveur réel

| Requête | Résultat |
|---|---|
| `GET /health` | `statut: ok`, modèle chargé en 2,9 s (disque froid) |
| Essai humain (`persuade_corpus`, 324 mots) | Humain, P(IA) = 0,006 |
| Essai GPT-4 (`radekgpt4`, 465 mots) | IA, P(IA) = 1,000 ; n-grammes « it's important to », « 's important to » |
| `POST /predict/batch`, 100 textes du test | 100/100 corrects, 395 ms |
| Texte vide | 422 « String should have at least 1 character » |

## Lancement

```bash
cd ~/projet_de_recherche_sur_la_detection_des_textes_generes_par_une_ia
.venv/bin/python -m uvicorn api.main:app --port 8000
```
Puis ouvrir http://localhost:8000/docs.

Remarque : `uvicorn` étant déjà installé dans Anaconda, la commande `.venv/bin/uvicorn` n'existe pas ;
`python -m uvicorn` fonctionne dans tous les cas.
