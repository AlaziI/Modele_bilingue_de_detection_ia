// Fonctions utilitaires partagées par les composants.

/** Nombre de mots, compté comme côté Python (str.split()). */
export const compterMots = (texte) => texte.trim().split(/\s+/).filter(Boolean).length;

export const pourcent = (p, decimales = 0) =>
  `${(p * 100).toLocaleString("fr-FR", { minimumFractionDigits: decimales, maximumFractionDigits: decimales })} %`;

export const nombre = (n) => n.toLocaleString("fr-FR");

export const NOMS_MODELES = {
  mnb: "Naive Bayes",
  sgd: "Régression logistique",
  lgb: "LightGBM",
  cat: "CatBoost",
};

export const MAX_CARACTERES = 20_000;

/** Classe CSS associée au verdict. */
export const classeLabel = (label) =>
  label === "IA" ? "ia" : label === "Humain" ? "humain" : "neutre";

/**
 * Niveau de confiance affiché à côté du verdict. Le verdict lui-même vient toujours de l'API ;
 * ce niveau ne fait que décrire l'éloignement de la probabilité par rapport au seuil.
 */
export function confiance(p, seuil) {
  const ecart = Math.abs(p - seuil);
  if (ecart < 0.1) return { texte: "Résultat incertain", niveau: "faible" };
  if (p >= 0.95 || p <= 0.05) return { texte: "Confiance élevée", niveau: "elevee" };
  return { texte: "Confiance modérée", niveau: "moderee" };
}

/** Nombre de modèles (sur 4) dont l'avis, au seuil 0,5, va dans le sens du verdict. */
export function accord(modeles, label) {
  const versIA = label === "IA";
  const valeurs = Object.values(modeles);
  return { n: valeurs.filter((p) => (p >= 0.5) === versIA).length, total: valeurs.length };
}

/** Indication de longueur commune à toutes les zones de saisie. */
export function etatLongueur(n, regles) {
  const { mots_min = 50, mots_fiable = 200 } = regles ?? {};
  const langues = languesDisponibles(regles).map((l) => NOMS_LANGUES[l]).join(" ou ");
  if (n === 0) return { etat: "", message: `Texte rédigé en ${langues} ${mots_fiable} mots ou plus recommandés.` };
  if (n < mots_min) return { etat: "erreur", message: `Trop court : encore ${mots_min - n} mot${mots_min - n > 1 ? "s" : ""} au minimum.` };
  if (n < mots_fiable) return { etat: "alerte", message: `Analyse possible, mais peu fiable sous ${mots_fiable} mots.` };
  return { etat: "ok", message: "Longueur suffisante pour une analyse fiable." };
}

/**
 * Découpe le texte en segments à surligner à partir des n-grammes de l'explication.
 * - seuls les n-grammes contenant au moins une lettre sont surlignés (« . » ou « ↵ » seuls
 *   surligneraient toute la ponctuation du texte) ;
 * - en cas de chevauchement, le n-gramme de plus forte contribution l'emporte.
 * Renvoie une liste de { texte, type: "ia" | "humain" | null, contribution }.
 */
export function segmenter(texte, explication) {
  if (!explication) return [{ texte, type: null }];
  const candidats = [
    ...explication.vers_ia.map((n) => ({ ...n, type: "ia" })),
    ...explication.vers_humain.map((n) => ({ ...n, type: "humain" })),
  ].filter((n) => /\p{L}/u.test(n.ngramme));

  const intervalles = [];
  for (const n of candidats) {
    // Les sauts de ligne en bordure (« ↵In conclusion, ») ne sont pas surlignés.
    const motif = n.ngramme.replaceAll("↵", "\n").trim();
    if (!motif) continue;
    let i = texte.indexOf(motif);
    while (i !== -1) {
      intervalles.push({ debut: i, fin: i + motif.length, type: n.type, contribution: n.contribution });
      i = texte.indexOf(motif, i + 1);
    }
  }
  intervalles.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const retenus = [];
  for (const iv of intervalles) {
    if (!retenus.some((r) => iv.debut < r.fin && r.debut < iv.fin)) retenus.push(iv);
  }
  retenus.sort((a, b) => a.debut - b.debut);

  const segments = [];
  let pos = 0;
  for (const r of retenus) {
    if (r.debut > pos) segments.push({ texte: texte.slice(pos, r.debut), type: null });
    segments.push({ texte: texte.slice(r.debut, r.fin), type: r.type, contribution: r.contribution });
    pos = r.fin;
  }
  if (pos < texte.length) segments.push({ texte: texte.slice(pos), type: null });
  return segments;
}

// Mots-outils les plus fréquents de chaque langue : leur proportion suffit à reconnaître la langue
// d'un texte de plusieurs dizaines de mots.
const MOTS_FR = new Set("le la les de des du un une et est que qui dans pour pas sur au aux avec ce cette ces sont il elle ils elles nous vous on mais ou donc je tu leur leurs être avoir plus comme son sa ses se ne".split(" "));
const MOTS_EN = new Set("the and of to is in that it for was on are with as be this have not but you they we at by from or an their which would can will there what about if has been his her its".split(" "));

/**
 * Langue probable du texte : "fr", "en" ou "inconnue" (texte trop court ou sans mots-outils connus).
 * Même règle que l'API (src/detector/textes/langue.py), qui choisit le détecteur selon cette langue.
 */
export function detecterLangue(texte) {
  const mots = texte.toLowerCase().match(/[a-zà-öø-ÿœ']+/g) ?? [];
  let fr = 0, en = 0;
  for (const m of mots) {
    const base = m.replace(/^(l|d|j|qu|n|s|c|m|t)'/, "");
    if (MOTS_FR.has(m) || MOTS_FR.has(base) || /^(l|d|j|qu|n|s|c)'/.test(m)) fr++;
    if (MOTS_EN.has(m)) en++;
  }
  if (fr + en < 5) return "inconnue";
  if (en >= 2 * fr) return "en";
  return fr >= 2 * en ? "fr" : "inconnue";
}

export const NOMS_LANGUES = { fr: "français", en: "anglais" };

/** Langues pour lesquelles l'API a chargé un détecteur (champ `modeles` de /health). */
export const languesDisponibles = (regles) => Object.keys(regles?.modeles ?? { en: true });

/** Avant l'analyse : avertissement si aucun détecteur n'est adapté à la langue du texte (sinon null). */
export function avertissementLangue(langue, regles) {
  if (languesDisponibles(regles).includes(langue)) return null;
  if (langue === "fr") {
    return "Ce texte semble rédigé en français, mais le détecteur français n'est pas chargé : il sera analysé par le détecteur anglais, dont le verdict ne serait pas significatif.";
  }
  return "La langue de ce texte n'a pas été reconnue : il sera analysé par le détecteur anglais, dont le verdict pourrait ne pas être significatif.";
}

/**
 * Section d'un document dont la langue n'a pas été reconnue, analysée par le détecteur de la langue du
 * document (routage de l'API avec `langue_document`) : ce n'est pas une erreur de langue.
 */
export const estRepliDocument = (r, langueDocument) =>
  !!langueDocument && r.langue_detectee === "inconnue" && r.langue === langueDocument;

/**
 * Après l'analyse : avertissement si la langue reconnue n'est pas celle du détecteur utilisé (sinon null).
 * `langueDocument` : pour une section de document, langue du document entier.
 */
export function avertissementResultat(r, langueDocument = null) {
  if (!r.langue_detectee || r.langue_detectee === r.langue || estRepliDocument(r, langueDocument)) return null;
  if (r.langue_detectee === "inconnue") {
    return `La langue de ce texte n'a pas été reconnue : il a été analysé par le détecteur ${NOMS_LANGUES[r.langue]}, dont le verdict pourrait ne pas être significatif.`;
  }
  return `Ce texte semble rédigé en ${NOMS_LANGUES[r.langue_detectee]}, mais il a été analysé par le détecteur ${NOMS_LANGUES[r.langue]} : son verdict ne serait pas significatif.`;
}

/** Formats de documents acceptés (extraction côté API). */
export const FORMATS_ACCEPTES = ".pdf,.docx,.doc,.odt,.rtf,.txt,.md";
export const FORMATS_LISIBLES = "PDF, Word (.docx, .doc), OpenDocument, RTF, texte";
export const estDocument = (f) => /\.(pdf|docx|doc|odt|rtf|txt|md)$/i.test(f.name);
export const TAILLE_MAX_FICHIER = 10 * 1024 * 1024;

/** Lit les fichiers texte déposés ou choisis par l'utilisateur. */
export async function lireFichiers(liste) {
  const fichiers = [...liste].filter((f) => f.type.startsWith("text/") || f.name.endsWith(".txt"));
  return Promise.all(fichiers.map(async (f) => ({ nom: f.name, texte: await f.text() })));
}

/** Fichier CSV téléchargeable à partir d'une liste d'objets. */
export function telechargerCSV(lignes, nomFichier) {
  const colonnes = Object.keys(lignes[0]);
  const echapper = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const contenu = [colonnes.join(","), ...lignes.map((l) => colonnes.map((c) => echapper(l[c])).join(","))].join("\n");
  telechargerBlob(new Blob(["﻿" + contenu], { type: "text/csv;charset=utf-8" }), nomFichier);
}

/** Propose un fichier (Blob) au téléchargement. */
export function telechargerBlob(blob, nomFichier) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: nomFichier });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);   // le téléchargement a le temps de démarrer
}
