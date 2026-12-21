// Thème sombre (par défaut), clair ou automatique (préférence du système).
// Seule donnée mémorisée par l'interface, et seulement quand l'utilisateur change de thème.
const CLE = "detecteur-theme-v2";
export const THEMES = ["sombre", "clair", "auto"];

export function lireTheme() {
  try {
    const t = localStorage.getItem(CLE);
    return THEMES.includes(t) ? t : "sombre";
  } catch {
    return "sombre";
  }
}

export function appliquerTheme(theme, memoriser = false) {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.dataset.theme = theme;
  if (memoriser) {
    try { localStorage.setItem(CLE, theme); } catch { /* stockage indisponible : le thème vaut pour la session */ }
  }
}
