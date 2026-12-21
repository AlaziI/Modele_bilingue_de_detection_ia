# Phase 6 Pondération de l'ensemble

## Objectif
Vérifier si les poids du `VotingClassifier` hérités de Kaggle (MNB 0,07 ; SGD, LightGBM, CatBoost 0,31)
sont adaptés, chercher de meilleures règles de combinaison, et déterminer si l'ensemble apporte réellement
un gain par rapport au meilleur modèle seul.

## Protocole
Le jeu de test (8 974 textes) n'intervient dans **aucun** choix.

1. Même découpage que l'entraînement complet : entraînement 35 894 / test 8 974 (stratifié, graine 42).
2. L'entraînement est redécoupé : sous-entraînement 28 715 / validation 7 179.
3. Les 4 modèles (hyperparamètres « complet ») sont entraînés sur le sous-entraînement ; leurs probabilités
   sur la validation servent à choisir les poids, le méta-modèle de stacking et le seuil de décision (F1 maximal).
4. Ces choix sont appliqués aux probabilités des modèles de `detecteur_complet.joblib` (entraînés sur les
   35 894 textes) sur le test. Intervalles de confiance à 95 % de la ROC-AUC par bootstrap (1 000 tirages).

Script : `scripts/phase6_poids.py` résultats bruts : `reports/phase6_resultats.json`.

## Rappels théoriques
- **Vote souple** : $\hat p(x) = \sum_k w_k \, p_k(x)$ avec $\sum_k w_k = 1$.
- **Moyenne des logits** : $\hat p(x) = \sigma\big(\tfrac{1}{K}\sum_k \operatorname{logit} p_k(x)\big)$,
  avec $\operatorname{logit} p = \log\frac{p}{1-p}$ et $\sigma(z) = \frac{1}{1+e^{-z}}$.
  Équivaut à une moyenne géométrique des rapports de cotes : chaque modèle « vote » sur une échelle additive.
- **Stacking** : régression logistique apprise sur la validation,
  $\hat p(x) = \sigma\big(b + \sum_k \beta_k \operatorname{logit} p_k(x)\big)$. Les coefficients $\beta_k$
  corrigent à la fois le poids et l'échelle (calibration) de chaque modèle.
- **Log loss** : $-\frac1n\sum_i [y_i \log \hat p_i + (1-y_i)\log(1-\hat p_i)]$ mesure la qualité des
  probabilités ; la **ROC-AUC** mesure seulement la qualité du classement.

## Résultats sur le test

| Configuration | ROC-AUC [IC 95 %] | Log loss | Seuil (val.) | F1 | FP | FN | Rappel IA à 0,5 % de FP |
|---|---|---|---|---|---|---|---|
| MNB seul | 0,99933 [0,99876 ; 0,99974] | 0,107 | 0,05 | 0,9867 | 0 | 92 | 0,995 |
| SGD seul | 0,99949 [0,99899 ; 0,99981] | 0,136 | 0,34 | 0,9926 | 34 | 18 | 0,994 |
| LightGBM seul | 0,99789 [0,99716 ; 0,99851] | 0,054 | 0,53 | 0,9782 | 35 | 116 | 0,958 |
| CatBoost seul | 0,99531 [0,99411 ; 0,99634] | 0,105 | 0,40 | 0,9664 | 49 | 182 | 0,939 |
| Vote poids d'origine | 0,99907 [0,99862 ; 0,99939] | 0,089 | 0,37 | 0,9842 | 32 | 78 | 0,972 |
| Vote poids égaux | 0,99924 [0,99882 ; 0,99954] | 0,082 | 0,33 | 0,9862 | 29 | 67 | 0,980 |
| Vote poids optimisés (log loss) : 0,25 / 0 / 0,75 / 0 | 0,99871 [0,99819 ; 0,99914] | 0,052 | 0,48 | 0,9806 | 26 | 108 | 0,971 |
| Vote poids optimisés (AUC) : 0,60 / 0,35 / 0,05 / 0 | 0,99955 [0,99906 ; 0,99986] | 0,089 | 0,155 | 0,9940 | 13 | 29 | 0,995 |
| **Moyenne des logits** (poids égaux) | **0,99962** [0,99927 ; 0,99985] | 0,045 | 0,10 | 0,9931 | 21 | 27 | 0,994 |
| **Stacking** (régression logistique) | 0,99959 [0,99919 ; 0,99986] | **0,013** | 0,54 | **0,9957** | **7** | **23** | **0,996** |

Poids du vote : ordre MNB / SGD / LightGBM / CatBoost. FP = humains classés IA ; FN = textes IA non détectés.
Coefficients du stacking : MNB 0,71 ; SGD 1,10 ; LightGBM 0,54 ; CatBoost −0,28 (constante 4,77).

## Analyse
1. **Les poids d'origine sont sous-optimaux** : le vote d'origine (0,99907) est inférieur à MNB seul et SGD seul.
   Le poids de 0,93 accordé aux arbres boostés, les modèles les plus faibles ici, dégrade l'ensemble.
2. **Cause : des calibrations incompatibles.** Part des probabilités extrêmes (< 0,01 ou > 0,99) sur la validation :
   MNB 90 %, LightGBM 62 %, SGD 25 %, CatBoost 13 %. Le vote souple fait la moyenne de grandeurs qui ne sont
   pas sur la même échelle ; un modèle très « tranché » (MNB) domine la moyenne quel que soit son poids nominal.
3. **Le critère d'optimisation compte.** Minimiser la log loss choisit LightGBM, le modèle le mieux calibré,
   mais dégrade le classement (AUC 0,99871). Maximiser l'AUC choisit MNB + SGD (0,99955).
   *Choix initial de la log loss : erreur méthodologique corrigée, conservée ici comme résultat.*
4. **Les deux règles qui neutralisent la calibration sont les meilleures** :
   - la moyenne des logits, sans aucun apprentissage, donne la meilleure AUC (0,99962) ;
   - le stacking donne de loin les meilleures probabilités (log loss 0,013 contre 0,089) et le moins d'erreurs
     (30 contre 110 pour le vote d'origine, soit −73 %).
5. **Signification statistique.** Les intervalles de confiance de l'AUC des meilleures configurations se recouvrent
   avec celui de SGD seul : en AUC, le gain de l'ensemble n'est pas significatif. En revanche, le nombre d'erreurs
   au seuil choisi (30 contre 52 pour SGD seul) et la log loss montrent un gain net du stacking.
6. **Le seuil de 0,5 n'est pas universel** : selon la règle, le seuil optimal sur la validation va de 0,05 à 0,54.
   Seul le stacking, qui calibre ses sorties, a un seuil optimal proche de 0,5.

## Décision
Le **stacking** (régression logistique sur les logits des 4 modèles) devient la règle de combinaison de référence
pour la suite (évaluation, API). Le vote d'origine est conservé comme référence de comparaison.
