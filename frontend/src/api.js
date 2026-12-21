// Appels à l'API FastAPI (relayés par le proxy Vite : /api/... -> http://127.0.0.1:8000/...)
const BASE = import.meta.env.VITE_API_URL ?? "/api";

// Les erreurs de validation de FastAPI (Pydantic) sont rédigées en anglais : on les traduit
// à partir de leur type, et on garde le message d'origine pour un type inconnu.
function traduire({ type, ctx = {}, loc = [] }) {
  const champ = loc.includes("textes") ? "Chaque texte" : "Le texte";
  switch (type) {
    case "missing": return "Champ manquant dans la requête.";
    case "string_type": return `${champ} doit être une chaîne de caractères.`;
    case "string_too_short": return `${champ} est vide.`;
    case "string_too_long": return `${champ} dépasse ${Number(ctx.max_length).toLocaleString("fr-FR")} caractères.`;
    case "too_short": return "Ajoutez au moins un texte.";
    case "too_long": return `Au plus ${ctx.max_length} textes par lot.`;
    case "json_invalid": return "Requête mal formée.";
    default: return null;
  }
}

async function requete(chemin, options = {}) {
  let rep;
  try {
    rep = await fetch(BASE + chemin, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
  } catch {
    throw new Error("API injoignable : lancez-la avec « .venv/bin/python -m uvicorn api.main:app --port 8000 ».");
  }
  const corps = await rep.json().catch(() => null);
  if (!rep.ok) {
    // Erreurs de validation FastAPI : { detail: [{ msg, loc }, ...] } ; autres : { detail: "..." }
    const detail = corps?.detail;
    const message = Array.isArray(detail)
      ? [...new Set(detail.map((d) => traduire(d) ?? d.msg))].join(" ")
      : detail;
    throw new Error(message || `Erreur ${rep.status}`);
  }
  return corps;
}

export const sante = () => requete("/health");

export const analyser = (texte, expliquer = true, details = false, langue = "auto") =>
  requete("/predict", { method: "POST", body: JSON.stringify({ texte, expliquer, details, langue }) });

/**
 * Envoie un document (PDF, Word…) à l'API, qui en extrait le texte.
 * XMLHttpRequest plutôt que fetch : lui seul donne la progression de l'envoi (onProgression(0..1)).
 */
export function extraireDocument(fichier, onProgression = () => {}) {
  return new Promise((resoudre, rejeter) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", BASE + "/extraire");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgression(e.loaded / e.total); };
    xhr.upload.onload = () => onProgression(1);
    xhr.onerror = () => rejeter(new Error("API injoignable : lancez-la avec « ./lancer.sh »."));
    xhr.onload = () => {
      let corps = null;
      try { corps = JSON.parse(xhr.responseText); } catch { /* réponse non JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) return resoudre(corps);
      const detail = corps?.detail;
      rejeter(new Error(typeof detail === "string" ? detail
        : xhr.status === 413 ? "Fichier trop volumineux." : `Erreur ${xhr.status}`));
    };
    const corps = new FormData();
    corps.append("fichier", fichier, fichier.name);
    xhr.send(corps);
  });
}

/**
 * Document soumis, rendu avec les sections jugées IA surlignées en jaune (« Inclure les détails » du rapport).
 * `sections` : [{ texte, probabilite }]. Renvoie { blob, nom, trouvees, total, note }.
 */
export async function surlignerDocument(fichier, sections) {
  const corps = new FormData();
  corps.append("fichier", fichier, fichier.name);
  corps.append("sections", JSON.stringify(sections));
  let rep;
  try {
    rep = await fetch(BASE + "/surligner", { method: "POST", body: corps });
  } catch {
    throw new Error("API injoignable : lancez-la avec « ./lancer.sh ».");
  }
  if (!rep.ok) {
    const detail = (await rep.json().catch(() => null))?.detail;
    throw new Error(typeof detail === "string" ? detail : `Erreur ${rep.status}`);
  }
  const disposition = rep.headers.get("Content-Disposition") ?? "";
  const nom = decodeURIComponent(/filename\*=UTF-8''([^;]+)/i.exec(disposition)?.[1] ?? "document_surligne");
  return {
    blob: await rep.blob(), nom,
    trouvees: Number(rep.headers.get("X-Sections-Trouvees") ?? 0),
    total: Number(rep.headers.get("X-Sections-Total") ?? 0),
    note: decodeURIComponent(rep.headers.get("X-Note-Format") ?? ""),
  };
}

/**
 * Analyse par lot. `langueDocument` ("fr" ou "en") : langue du document dont les textes sont les sections ;
 * une section dont la langue n'est pas reconnue (tableaux, chiffres, citations…) va alors au détecteur du document.
 */
export const analyserLot = (textes, langueDocument = null) =>
  requete("/predict/batch", { method: "POST", body: JSON.stringify(
    langueDocument ? { textes, langue_document: langueDocument } : { textes }) });
