#!/usr/bin/env bash
# Prépare une machine pour le détecteur, de A à Z, en une commande.
#
#   ./installer.sh                 installation complète (paquets système, Git LFS, Python, interface, tests)
#   ./installer.sh --avec-ocr      ajoute la lecture des PDF scannés (Tesseract + pytesseract)
#   ./installer.sh --jupyter       déclare aussi le noyau Jupyter « Python (detectia) » pour les notebooks
#   ./installer.sh --sans-systeme  ne touche pas aux paquets système (pas de sudo) : vérifie seulement leur présence
#   ./installer.sh --sans-tests    saute les tests finaux
#   ./installer.sh --aide          affiche cette aide
#
# Le script peut être relancé sans risque : ce qui est déjà en place est conservé.
# Prévu pour Ubuntu 24.04 ou plus récent (et Debian 12 ou plus récent). Ensuite : ./lancer.sh
set -euo pipefail
cd "$(dirname "$0")"

# --- Options ---
AVEC_OCR=0; JUPYTER=0; SYSTEME=1; TESTS=1
for arg in "$@"; do
  case "$arg" in
    --avec-ocr) AVEC_OCR=1 ;;
    --jupyter) JUPYTER=1 ;;
    --sans-systeme) SYSTEME=0 ;;
    --sans-tests) TESTS=0 ;;
    -h|--aide|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "✗ Option inconnue « $arg » (voir ./installer.sh --aide)" >&2; exit 1 ;;
  esac
done

PYTHON_MIN="3.12"      # versions figées de requirements.txt : Python 3.12 ou plus récent
NODE_MIN=18            # Vite 6 : Node.js 18 ou plus récent

ETAPE=0
etape() { ETAPE=$((ETAPE + 1)); echo; echo "[$ETAPE/7] $*"; }
info() { echo "  → $*"; }
ok() { echo "  ✓ $*"; }
attention() { echo "  ! $*"; }
erreur() { echo; echo "✗ $*" >&2; exit 1; }
echec() { echo; echo "✗ Échec à l'étape $ETAPE (ligne $1). Corrigez le problème ci-dessus puis relancez ./installer.sh" >&2; }
trap 'echec $LINENO' ERR

# Python >= 3.12 disponible sur la machine : le plus récent d'abord
trouver_python() {
  local cmd
  for cmd in python3.14 python3.13 python3.12 python3; do
    if command -v "$cmd" >/dev/null && "$cmd" -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>/dev/null; then
      echo "$cmd"; return 0
    fi
  done
  return 1
}

echo "Installation du détecteur de textes générés par IA dans : $PWD"
[ -f requirements.txt ] && [ -d api ] && [ -d frontend ] || erreur "Lancer ce script depuis le dossier du dépôt cloné."

# ---------------------------------------------------------------------------------------------
etape "Paquets système"
# Paquet apt → commande qui prouve qu'il est déjà là (rien n'est réinstallé inutilement)
declare -A PAQUETS=(
  [git]=git [git-lfs]=git-lfs [curl]=curl [iproute2]=ss
  [python3]=python3 [python3-venv]="" [python3-pip]=""
  [nodejs]=node [npm]=npm
  [poppler-utils]=pdftotext [libreoffice-writer-nogui]=soffice
)
[ "$AVEC_OCR" = 1 ] && PAQUETS[tesseract-ocr]=tesseract && PAQUETS[tesseract-ocr-fra]=""

manquants=()
for paquet in "${!PAQUETS[@]}"; do
  cmd="${PAQUETS[$paquet]}"
  if [ -n "$cmd" ]; then
    command -v "$cmd" >/dev/null || manquants+=("$paquet")
  elif command -v dpkg-query >/dev/null; then
    dpkg-query -W -f='${Status}' "$paquet" 2>/dev/null | grep -q "ok installed" || manquants+=("$paquet")
  fi
done

if [ ${#manquants[@]} -eq 0 ]; then
  ok "Tous les paquets système sont déjà installés."
elif [ "$SYSTEME" = 0 ]; then
  attention "Paquets manquants (non installés, option --sans-systeme) : ${manquants[*]}"
elif command -v apt-get >/dev/null; then
  info "Installation de : ${manquants[*]} (votre mot de passe peut être demandé)"
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq "${manquants[@]}"
  ok "Paquets système installés."
else
  attention "apt-get introuvable (système autre qu'Ubuntu ou Debian). Installez vous-même : ${manquants[*]}"
  attention "Voir MISE_EN_PLACE.md, section A.9 (Windows et macOS)."
fi

# ---------------------------------------------------------------------------------------------
etape "Versions de Python et de Node.js"
PY_SYS=$(trouver_python) || erreur "Python $PYTHON_MIN ou plus récent est introuvable (python3 --version : $(python3 --version 2>&1 || echo absent)). Voir MISE_EN_PLACE.md, section A.2."
ok "Python : $("$PY_SYS" --version) ($(command -v "$PY_SYS"))"

command -v node >/dev/null || erreur "Node.js est introuvable : sudo apt install nodejs npm"
NODE_VERSION=$(node -p "process.versions.node.split('.')[0]")
[ "$NODE_VERSION" -ge "$NODE_MIN" ] || erreur "Node.js $(node --version) est trop ancien (il faut la version $NODE_MIN ou plus récente) : installez-le depuis https://nodejs.org"
ok "Node.js : $(node --version), npm : $(npm --version)"

command -v pdftotext >/dev/null && ok "Lecture des PDF : pdftotext" || attention "pdftotext absent : les PDF seront lus par pypdf, moins précis (sudo apt install poppler-utils)"
command -v soffice >/dev/null || command -v libreoffice >/dev/null \
  && ok "Formats .doc, .odt, .rtf : LibreOffice" || attention "LibreOffice absent : les .doc, .odt et .rtf seront refusés (sudo apt install libreoffice-writer-nogui)"

# ---------------------------------------------------------------------------------------------
etape "Fichiers Git LFS (grands modèles)"
POINTEURS=()
for f in models/detecteur_complet.joblib models/detecteur_rapide.joblib; do
  [ -f "$f" ] && head -c 40 "$f" | grep -q "git-lfs" && POINTEURS+=("$f")
done
if [ ${#POINTEURS[@]} -eq 0 ]; then
  ok "Les grands modèles sont présents (ou n'ont pas été clonés)."
elif ! command -v git-lfs >/dev/null; then
  attention "Git LFS absent : ${POINTEURS[*]} ne sont que des pointeurs. Sans effet sur l'API ; pour les obtenir : sudo apt install git-lfs, puis relancer ce script."
elif [ ! -d .git ]; then
  attention "Ce dossier n'est pas un clone Git : impossible de télécharger ${POINTEURS[*]}."
else
  info "Téléchargement des grands modèles (environ 340 Mo)…"
  git lfs install >/dev/null
  git lfs pull
  ok "Grands modèles téléchargés."
fi
for f in models/detecteur_final.joblib models/detecteur_fr.joblib; do
  [ -f "$f" ] || erreur "Modèle manquant : $f (le clone est incomplet : vérifiez « git status »)."
done
ok "Modèles de l'API : detecteur_final.joblib (anglais), detecteur_fr.joblib (français)"

# ---------------------------------------------------------------------------------------------
etape "Environnement Python (.venv) et dépendances"
PY=".venv/bin/python"
if [ -x "$PY" ] && ! "$PY" -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>/dev/null; then
  attention "L'environnement .venv existant est inutilisable ou trop ancien : il est recréé."
  rm -rf .venv
fi
if [ ! -x "$PY" ]; then
  info "Création de .venv avec $PY_SYS…"
  "$PY_SYS" -m venv .venv || erreur "Création de .venv impossible : sudo apt install python3-venv"
fi
ok "Environnement : $("$PY" --version)"
info "Installation des bibliothèques de requirements.txt (quelques minutes la première fois)…"
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install --quiet -r requirements.txt
if [ "$AVEC_OCR" = 1 ]; then
  info "Bibliothèques de l'OCR…"
  "$PY" -m pip install --quiet pytesseract==0.3.13 pdf2image==1.17.0 pillow==12.3.0
fi
"$PY" -m pip check >/dev/null || attention "pip signale des dépendances incohérentes (voir « $PY -m pip check »)."
"$PY" -c "import sys; sys.path.insert(0, 'src'); import joblib; joblib.load('models/detecteur_final.joblib')" \
  || erreur "Le modèle anglais ne se charge pas avec ces bibliothèques : voir la section Dépannage de MISE_EN_PLACE.md."
ok "Bibliothèques installées, modèle anglais chargé."

# ---------------------------------------------------------------------------------------------
etape "Interface web (npm ci, puis compilation)"
(cd frontend && npm ci --no-audit --no-fund --loglevel=error >/dev/null)
(cd frontend && npm run build --silent >/dev/null)
[ -f frontend/dist/index.html ] || erreur "La compilation de l'interface n'a pas produit frontend/dist/index.html."
ok "Interface compilée dans frontend/dist/"

# ---------------------------------------------------------------------------------------------
etape "Noyau Jupyter (notebooks)"
if [ "$JUPYTER" = 1 ]; then
  "$PY" -m ipykernel install --user --name detectia --display-name "Python (detectia)" >/dev/null
  ok "Noyau « Python (detectia) » déclaré : choisissez-le dans les notebooks."
else
  info "Ignoré (ajouter --jupyter pour déclarer le noyau « Python (detectia) »)."
fi

# ---------------------------------------------------------------------------------------------
etape "Tests"
if [ "$TESTS" = 1 ]; then
  info "Exécution des tests (environ une minute)…"
  JOURNAL=$(mktemp)
  if ! "$PY" -m pytest -q tests >"$JOURNAL" 2>&1; then
    tail -25 "$JOURNAL"; rm -f "$JOURNAL"
    erreur "Des tests échouent (détail ci-dessus ; pour tout voir : $PY -m pytest tests)."
  fi
  ok "Tests réussis : $(grep -E "passed|failed" "$JOURNAL" | tail -1 | sed 's/=//g; s/^ *//')"
  rm -f "$JOURNAL"
else
  info "Ignorés (option --sans-tests)."
fi

trap - ERR
chmod +x lancer.sh 2>/dev/null || true
echo
echo "✓ Installation terminée."
echo "  Lancer le détecteur :          ./lancer.sh        puis ouvrir http://localhost:8000"
echo "  Mode développement :           ./lancer.sh dev    puis ouvrir http://localhost:5173"
echo "  Guide détaillé et dépannage :  MISE_EN_PLACE.md"
