# Phase 7 Évaluation scientifique : généralisation, longueur des textes, seuil

## Objectif
Le découpage aléatoire de la phase 6 mesure la performance sur des textes « du même type » que l'entraînement
(mêmes générateurs, mêmes sujets). Un détecteur réel rencontrera des générateurs et des sujets nouveaux, et des
textes de longueurs variées. Cette phase mesure la robustesse à ces trois changements de distribution.

Combinaisons comparées : **vote d'origine** (poids Kaggle), **moyenne des logits**, **stacking** (méta-modèle
appris en phase 6).

---

## 7a. Générateurs et sujets jamais vus

### Protocole
Chaque expérience réentraîne tout le pipeline (BPE, TF-IDF, 4 modèles) **sans** les textes testés.
Contrainte de temps sur le PC : 50 % du corpus (22 434 textes), profil « rapide » (LightGBM/CatBoost : 300
itérations). La « référence » (découpage aléatoire stratifié, mêmes réglages) sert de point de comparaison.

- **Générateur non vu** : tous les textes d'une famille de générateurs sont retirés de l'entraînement et placés
  dans le test, avec 20 % des textes humains (tenus à l'écart) pour que la ROC-AUC soit calculable.
  Familles reconstituées d'après les noms de sources : Mistral (3 sources), Llama (3), Claude (2), PaLM (2),
  GPT (`chat_gpt_moth`, `radekgpt4`), Falcon, Cohere. `radek_500` (modèle non précisé) reste toujours en entraînement.
- **Sujets non vus** : les 15 sujets sont répartis aléatoirement (graine 42) en 3 groupes de 5 ; chaque groupe sert
  de test à son tour.
  - groupe 1 : *Driverless cars, Exploring Venus, Grades for extracurricular activities, Community service, A Cowboy Who Rode the Waves* ;
  - groupe 2 : *Phones and driving, The Face on Mars, Mandatory extracurricular activities, Does the electoral college work?, Cell phones at school* ;
  - groupe 3 : *Distance learning, Seeking multiple opinions, Car-free cities, Summer projects, Facial action coding system*.

Limite : le stacking réutilise le méta-modèle de la phase 6, appris sur les modèles « complet » ; ici les modèles
sont « rapides » et calibrés différemment. Ses résultats sont donc plutôt une borne basse.

Scripts : `scripts/phase7_generalisation.py` résultats : `reports/phase7_generalisation.json`,
figure `reports/figures/phase7_generalisation.png`.

### Résultats

| Expérience | Test IA / humains | AUC MNB | AUC SGD | AUC LGBM | AUC Cat | AUC vote orig. | AUC stacking | Rappel IA vote orig. | Rappel IA stacking | FP humains stacking |
|---|---|---|---|---|---|---|---|---|---|---|
| Référence (aléatoire) | 1 750 / 2 737 | 0,9989 | 0,9993 | 0,9964 | 0,9943 | 0,9984 | 0,9994 | 95,7 % | 98,9 % | 0,18 % |
| Mistral non vu | 2 628 / 2 737 | 0,9981 | 0,9980 | 0,9937 | 0,9941 | 0,9974 | 0,9983 | 93,9 % | 97,7 % | 0,04 % |
| **Llama non vu** | 2 008 / 2 737 | 0,9755 | 0,9779 | 0,9621 | 0,9257 | 0,9735 | 0,9821 | **58,5 %** | **70,0 %** | 0,11 % |
| Claude non vu | 980 / 2 737 | 0,9972 | 0,9996 | 0,9973 | 0,9959 | 0,9987 | 0,9997 | 96,8 % | 95,0 % | 0,11 % |
| PaLM non vu | 830 / 2 737 | 1,0000 | 1,0000 | 0,9901 | 0,9872 | 0,9984 | 1,0000 | 88,2 % | 99,9 % | 0,33 % |
| GPT non vu | 1 304 / 2 737 | 1,0000 | 0,9992 | 0,9664 | 0,9415 | 0,9904 | 0,9999 | 67,7 % | 97,7 % | 0,07 % |
| Falcon non vu | 568 / 2 737 | 1,0000 | 1,0000 | 0,9980 | 0,9969 | 0,9995 | 1,0000 | 96,8 % | 99,8 % | 0,18 % |
| Cohere non vu | 174 / 2 737 | 0,9971 | 0,9969 | 0,9856 | 0,9837 | 0,9937 | 0,9981 | 85,6 % | 94,3 % | 0,22 % |
| Sujets non vus (1) | 1 148 / 4 159 | 0,9925 | 0,9976 | 0,9895 | 0,9897 | 0,9949 | 0,9977 | 89,7 % | 98,1 % | 0,65 % |
| Sujets non vus (2) | 2 110 / 4 456 | 0,9960 | 0,9971 | 0,9730 | 0,9418 | 0,9869 | 0,9982 | 70,8 % | 97,9 % | 1,10 % |
| Sujets non vus (3) | 5 490 / 5 071 | 0,9972 | 0,9957 | 0,9888 | 0,9856 | 0,9944 | 0,9980 | 86,2 % | 98,7 % | 2,13 % |

Rappel IA et FP mesurés au seuil 0,5.

### Analyse
1. **La plupart des générateurs non vus restent bien détectés** (AUC stacking ≥ 0,998 pour Mistral, Claude, PaLM,
   GPT, Falcon, Cohere) : le détecteur capte en partie un style « LLM » commun, et pas seulement les tics d'un modèle.
2. **Llama est l'exception** : sans Llama à l'entraînement, l'AUC tombe à 0,982 et seulement 70 % des textes Llama
   sont détectés (59 % avec le vote d'origine). Les sorties de Llama-2 (chat 7B et 70B) sont donc stylistiquement
   plus éloignées des autres générateurs du corpus. Conséquence pratique : un détecteur doit être réentraîné quand
   apparaît une nouvelle famille de modèles.
3. **Changement de sujet** : l'AUC reste élevée (≥ 0,997 avec stacking), mais le seuil se décale : le vote d'origine
   ne détecte plus que 71 % des textes IA du groupe 2, et le stacking, qui garde ~98 % de rappel, voit ses faux
   positifs monter jusqu'à 2,1 % (groupe 3). Une partie de ce qu'apprennent les modèles est liée au sujet.
4. **Les modèles linéaires généralisent mieux que les arbres** dans les 11 expériences : MNB et SGD perdent au plus
   ~0,02 d'AUC, LightGBM et CatBoost jusqu'à 0,07 (CatBoost, Llama non vu). Les arbres, qui ne voient que 20 000
   n-grammes sélectionnés, semblent s'appuyer davantage sur des n-grammes spécifiques aux sujets ou aux générateurs.
5. **Le stacking est la meilleure règle partout en AUC**, et la plus stable en rappel ; la moyenne des logits est
   proche en AUC mais son seuil 0,5 est mal placé (rappel parfois inférieur au vote d'origine).

---

## 7b. Longueur des textes

### Protocole
Modèle complet (`detecteur_complet.joblib`), jeu de test de 8 974 textes. (1) Performances par tranche de longueur.
(2) Chaque texte de test est **tronqué** à ses N premiers mots (N = 25, 50, 100, 200) et réévalué.
Script : `scripts/phase7_seuil_longueur.py` résultats : `reports/phase7_seuil_longueur.json`,
figures `phase7_textes_courts.png` et `phase7_seuil.png`.

### Par tranche de longueur (textes complets)

| Mots | Textes (IA / humains) | Exactitude vote orig. | Exactitude stacking | AUC stacking |
|---|---|---|---|---|
| < 200 | 683 (251 / 432) | 92,5 % | 99,3 % | 0,9999 |
| 200–299 | 2 248 (1 025 / 1 223) | 98,2 % | 99,8 % | 0,9998 |
| 300–399 | 2 797 (1 541 / 1 256) | 98,8 % | 99,8 % | 0,9999 |
| 400–599 | 2 264 (630 / 1 634) | 98,7 % | 99,4 % | 0,9988 |
| ≥ 600 | 982 (53 / 929) | 100 % | 99,9 % | 1,0000 |

### Textes tronqués

| Mots conservés | AUC MNB | AUC SGD | AUC LGBM | AUC Cat | AUC vote orig. | AUC stacking | Rappel IA vote orig. | FP humains vote orig. | Rappel IA stacking | FP humains stacking |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 0,985 | 0,975 | 0,824 | 0,839 | 0,968 | 0,985 | 20 % | 0,05 % | 99,7 % | **61 %** |
| 50 | 0,995 | 0,991 | 0,890 | 0,899 | 0,978 | 0,994 | 43 % | 0,13 % | 99,6 % | 32 % |
| 100 | 0,998 | 0,997 | 0,942 | 0,940 | 0,987 | 0,998 | 67 % | 0,29 % | 99,5 % | 10 % |
| 200 | 0,999 | 0,999 | 0,976 | 0,970 | 0,993 | 0,999 | 83 % | 0,46 % | 99,2 % | 2,1 % |
| complet | 0,999 | 0,9995 | 0,998 | 0,995 | 0,999 | 0,9996 | 96 % | 0,26 % | 99,5 % | 0,18 % |

### Analyse
1. **Le classement résiste aux textes courts** : avec 25 mots, l'AUC du stacking est encore de 0,985 (MNB seul : 0,985).
   Les arbres boostés s'effondrent (0,82–0,84) : sur un texte court, très peu des 20 000–50 000 n-grammes
   sélectionnés sont présents.
2. **Mais le seuil ne se transfère pas** : la distribution des probabilités se déplace avec la longueur.
   À 25 mots, le vote d'origine ne détecte que 20 % des textes IA, et le stacking accuse 61 % des humains.
   Un texte court n'est donc pas « indétectable », mais une décision binaire au seuil fixe n'y a pas de sens.
3. Les textes complets de moins de 200 mots sont bien classés (exactitude 99,3 % avec stacking) : la difficulté
   vient de la troncature (textes plus courts que tout ce que le modèle a vu), pas des essais courts du corpus.

### Recommandations pour l'API (phase 9)
- refuser ou signaler les textes de moins de ~150–200 mots (« résultat peu fiable ») ;
- piste d'amélioration : seuil dépendant de la longueur, ou entraînement sur des extraits de longueurs variées
  (augmentation de données par troncature).

---

## 7c. Seuil de décision
Le seuil du stacking choisi sur la validation (0,54) est proche de l'optimum du test (figure `phase7_seuil.png`) :
la précision et le rappel restent tous deux ≥ 99 % de 0,3 à 0,7 (F1 entre 0,9946 et 0,9959). C'est l'effet de la
calibration apportée par le stacking ; avec le vote d'origine, le seuil optimal (0,37) s'écarte de 0,5.

## Synthèse pour le mémoire
- Sur des textes du même type que l'entraînement, le détecteur est quasi parfait (AUC 0,9996, 30 erreurs sur 8 974).
- Cette performance **surestime** la performance réelle : un générateur inconnu (Llama) fait chuter la détection
  à 70 %, un sujet inconnu fait monter les faux positifs jusqu'à 2 %, un texte court rend le seuil inopérant.
- La règle de combinaison compte autant que les modèles : le stacking est meilleur que les poids Kaggle dans
  toutes les expériences.
