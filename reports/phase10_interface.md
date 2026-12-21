# Phase 10 Interface web React

## Objectif
Permettre à un utilisateur non technicien de tester le détecteur : saisir un texte, lire le verdict et
comprendre sur quoi il repose, comparer deux textes, analyser un ensemble de textes.

## Choix techniques
- **React 19 + Vite 6**, en JavaScript (JSX) : outillage standard, démarrage instantané, code lisible.
  Aucune bibliothèque d'interface ni de graphiques : la jauge est un SVG de 30 lignes, les barres sont du CSS.
- **Proxy Vite** : le navigateur appelle `/api/...`, Vite relaie vers `http://127.0.0.1:8000`. Pas de requête
  cross-origin en développement ; la configuration CORS de l'API reste une seconde barrière.
- Les règles (seuil 0,54, 50 / 200 mots) sont lues depuis `/health` : l'interface n'a aucune valeur codée en dur
  qui pourrait diverger du modèle.
- Thème clair / sombre automatique (préférence du système), mise en page adaptée au téléphone (vérifiée à 375 px).

## Structure (`frontend/src/`)

| Fichier | Rôle |
|---|---|
| `api.js` | appels `/health`, `/predict`, `/predict/batch` ; messages d'erreur en français (API arrêtée, validation) |
| `App.jsx` | en-tête avec état de l'API, onglets, avertissement sur les limites |
| `components/Analyser.jsx` | saisie, exemples, analyse avec explication |
| `components/Comparer.jsx` | deux textes côte à côte, phrase de synthèse |
| `components/Lot.jsx` | textes séparés par `---` ou fichiers `.txt` (≤ 100), tableau, export CSV |
| `components/Resultat.jsx` | jauge, verdict, fiabilité, avis des 4 modèles, explication et texte surligné |
| `components/ZoneTexte.jsx` | zone de saisie avec compteur de mots et indication de fiabilité |
| `components/Jauge.jsx` | jauge semi-circulaire SVG avec repère du seuil |
| `outils.js` | comptage des mots (identique à Python), format français, surlignage, CSV |
| `exemples.js` | deux textes d'exemple rédigés pour la démonstration (hors corpus) |

## Explication visuelle
L'API renvoie les 10 n-grammes du texte qui poussent le plus vers « IA » et vers « humain » (modèle SGD).
L'interface les surligne dans le texte. Règles :
- seuls les n-grammes contenant une lettre sont surlignés (un « . » seul surlignerait toute la ponctuation) ;
- en cas de chevauchement, le n-gramme de plus forte contribution l'emporte ;
- côté API, les n-grammes imbriqués (« it is important » ⊂ « it is important to ») sont dédoublonnés.

## Vérification (navigateur, API réelle)

| Test | Résultat |
|---|---|
| Exemple « style assistant IA » (234 mots) | IA, 100 % ; 4 modèles d'accord ; expressions « Additionally, », « it is important to », « Furthermore, », « In conclusion, », « Ultimately, » |
| Exemple « style élève » (226 mots) | Humain, 0 % ; expressions « Alot of », « I think », « at the end of the day » côté humain |
| Comparer les deux exemples | synthèse « Le texte B est jugé plus probablement généré par IA : 100 % contre 0 % » |
| Lot de 3 textes dont un de 8 mots | 0,2 % Humain / Trop court / 100 % IA |
| Écran 375 px, thème clair | lisible, pas de défilement horizontal |
| Console du navigateur | aucune erreur |
| `npm run build` | 204 Ko de JavaScript (66 Ko compressé) |

## Observations utiles pour le mémoire
- L'explication rend visible ce que le modèle a appris : connecteurs et formules de prudence typiques des LLM
  d'un côté, fautes et tournures orales d'élèves de l'autre.
- Elle rend aussi visible un biais : côté « humain » apparaissent des mots du **sujet** de l'essai
  (« classes from home », « students should be »), ce qui illustre la dépendance au sujet mesurée en phase 7.
- Un texte qui imite le style « élève » (fautes volontaires) pourrait tromper le détecteur : piste pour
  l'évaluation de robustesse (phase 11).
