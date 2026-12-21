import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// En développement, les appels à /api/... sont relayés vers l'API FastAPI (port 8000) :
// le navigateur ne parle qu'au serveur Vite, il n'y a donc pas de requête cross-origin.
export default defineConfig({
  plugins: [react()],
  // Aucun fichier intégré en data: URI (polices notamment) : la politique de sécurité de l'API
  // n'autorise que les ressources servies par le serveur lui-même (default-src 'self').
  build: { assetsInlineLimit: 0 },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${process.env.API_PORT ?? 8000}`,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
