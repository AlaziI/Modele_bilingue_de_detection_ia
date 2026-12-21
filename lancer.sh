#!/usr/bin/env bash
# Démarre le détecteur en une commande.
#
#   ./lancer.sh          mode « production » : compile l'interface, un seul serveur → http://localhost:8000
#   ./lancer.sh dev      mode développement : API (8000) + Vite (5173, rechargement à chaud) → http://localhost:5173
#
# Ctrl+C arrête tout.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-prod}"
PY=".venv/bin/python"
API_PORT="${API_PORT:-8000}"     # modifiables : API_PORT=8001 ./lancer.sh
VITE_PORT="${VITE_PORT:-5173}"

erreur() { echo "✗ $*" >&2; exit 1; }

port_libre() {
  if ss -ltn "sport = :$1" | grep -q LISTEN; then
    local pid
    pid=$(ss -ltnp "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    erreur "Le port $1 est déjà utilisé${pid:+ (processus $pid : $(ps -o comm= -p "$pid"))}. Arrêtez-le d'abord${pid:+ : kill $pid}"
  fi
}

attendre_api() {
  for _ in $(seq 1 60); do
    curl -sf "http://127.0.0.1:$API_PORT/health" >/dev/null && return 0
    kill -0 "$API_PID" 2>/dev/null || erreur "L'API s'est arrêtée au démarrage (voir les messages ci-dessus)."
    sleep 0.5
  done
  erreur "L'API ne répond pas après 30 s."
}

# --- Vérifications ---
[ -x "$PY" ] || erreur "Environnement Python absent : voir « Installation » dans le README."
[ -f models/detecteur_final.joblib ] || erreur "Modèle absent : lancer « $PY scripts/phase8_export.py »."
[ "$MODE" = prod ] || [ "$MODE" = dev ] || erreur "Mode inconnu « $MODE » (attendu : prod ou dev)."
command -v npm >/dev/null || erreur "npm introuvable : sudo apt install nodejs npm"
port_libre $API_PORT
[ "$MODE" = dev ] && port_libre $VITE_PORT

[ -d frontend/node_modules ] || (echo "→ Installation des dépendances de l'interface…" && cd frontend && npm install --no-audit --no-fund)

PIDS=()
arreter() { trap - EXIT INT TERM; echo; echo "→ Arrêt…"; kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap arreter EXIT INT TERM

if [ "$MODE" = prod ]; then
  echo "→ Compilation de l'interface…"
  (cd frontend && npm run build --silent >/dev/null)
fi

echo "→ Démarrage de l'API…"
"$PY" -m uvicorn api.main:app --host 127.0.0.1 --port $API_PORT --log-level warning &
API_PID=$!; PIDS+=("$API_PID")
attendre_api

if [ "$MODE" = dev ]; then
  (cd frontend && API_PORT=$API_PORT exec npm run dev -- --host 127.0.0.1 --port $VITE_PORT --strictPort --clearScreen false) &
  PIDS+=("$!")
  for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$VITE_PORT/" >/dev/null && break; sleep 0.5; done
  URL="http://localhost:$VITE_PORT"
else
  URL="http://localhost:$API_PORT"
fi

echo
echo "✓ Détecteur prêt : $URL"
echo "  Documentation de l'API : http://localhost:$API_PORT/docs"
echo "  Ctrl+C pour arrêter."
wait -n "${PIDS[@]}"
