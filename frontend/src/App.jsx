import { useCallback, useEffect, useState } from "react";
import { sante } from "./api.js";
import APropos from "./components/APropos.jsx";
import Analyser from "./components/Analyser.jsx";
import Comparer from "./components/Comparer.jsx";
import Icone from "./components/Icone.jsx";
import Lot from "./components/Lot.jsx";
import { THEMES, appliquerTheme, lireTheme } from "./theme.js";

const ONGLETS = [
  { id: "analyser", titre: "Analyser", detail: "un texte", icone: "analyser", Composant: Analyser },
  { id: "comparer", titre: "Comparer", detail: "deux textes", icone: "comparer", Composant: Comparer },
  { id: "lot", titre: "Lot", detail: "plusieurs textes", icone: "lot", Composant: Lot },
];
const ICONES_THEME = { auto: "auto", clair: "soleil", sombre: "lune" };

export default function App() {
  const [onglet, setOnglet] = useState("analyser");
  const [infos, setInfos] = useState(null);       // réponse de /health
  const [erreurApi, setErreurApi] = useState(null);
  const [theme, setTheme] = useState(lireTheme);
  const [apropos, setApropos] = useState(false);

  const verifier = useCallback(() => {
    setErreurApi(null);
    setInfos(null);
    sante().then(setInfos).catch((e) => setErreurApi(e.message));
  }, []);
  useEffect(verifier, [verifier]);

  function changerTheme() {
    const suivant = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    setTheme(suivant);
    appliquerTheme(suivant, true);
  }

  // Navigation au clavier entre onglets (flèches gauche / droite)
  function clavierOnglets(e) {
    const i = ONGLETS.findIndex((o) => o.id === onglet);
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    const suivant = ONGLETS[(i + d + ONGLETS.length) % ONGLETS.length].id;
    setOnglet(suivant);
    document.getElementById(`onglet-${suivant}`)?.focus();
  }

  const regles = infos?.statut === "ok" ? infos : null;

  return (
    <div className="page">
      <header className="entete">
        <div className="marque">
          <img className="logo" src="/logo-uam.png" width="52" height="52"
               alt="Logo de l'Université Abdou Moumouni de Niamey" />
          <div>
            <h1>Détecteur de textes <span className="degrade">générés par IA</span></h1>
            <p className="sous-titre">Université Abdou Moumouni de Niamey · Mémoire de Master 2 IFA</p>
          </div>
        </div>
        <div className="entete-actions">
          <EtatApi infos={infos} erreur={erreurApi} onReessayer={verifier} />
          <button className="icone-seule" onClick={() => setApropos(true)} title="À propos du modèle" aria-label="À propos du modèle">
            <Icone nom="info" />
          </button>
          <button className="icone-seule" onClick={changerTheme}
                  title={`Thème : ${theme} (cliquer pour changer)`} aria-label={`Thème ${theme}, changer`}>
            <Icone nom={ICONES_THEME[theme]} />
          </button>
        </div>
      </header>

      {erreurApi && (
        <div className="bandeau-erreur" role="alert">
          <Icone nom="alerte" taille={18} />
          <span>{erreurApi}</span>
          <button onClick={verifier}>Réessayer</button>
        </div>
      )}

      <nav className="onglets" role="tablist" aria-label="Modes d'analyse" onKeyDown={clavierOnglets}>
        {ONGLETS.map((o) => (
          <button key={o.id} id={`onglet-${o.id}`} role="tab" aria-selected={onglet === o.id}
                  aria-controls={`panneau-${o.id}`} tabIndex={onglet === o.id ? 0 : -1}
                  className={onglet === o.id ? "actif" : ""} onClick={() => setOnglet(o.id)}>
            <Icone nom={o.icone} taille={17} />
            <span>{o.titre} <span className="onglet-detail">{o.detail}</span></span>
          </button>
        ))}
      </nav>

      {/* Les onglets restent montés : on garde le texte saisi en changeant d'onglet. */}
      {ONGLETS.map(({ id, Composant }) => (
        <div key={id} id={`panneau-${id}`} role="tabpanel" aria-labelledby={`onglet-${id}`} hidden={onglet !== id}>
          <Composant regles={regles} />
        </div>
      ))}

      <footer>
        <p>
          <Icone nom="info" taille={14} /> <strong>Outil de recherche un score n'est pas une preuve.</strong>{" "}
          {regles?.modeles?.fr
            ? <>Deux détecteurs : anglais (essais d'élèves, corpus DAIGT v2) et français (mémoires et thèses de l'UAM).
                Les performances baissent sur d'autres types de textes, sur les textes courts, sur des générateurs
                absents de l'entraînement et, en français, sur les réécritures fidèles d'un texte existant.</>
            : <>Entraîné sur des essais d'élèves en anglais (corpus DAIGT v2) : les performances baissent sur d'autres
                types de textes, sur les textes courts et sur des générateurs absents de l'entraînement.</>}{" "}
          <button className="lien" onClick={() => setApropos(true)}>En savoir plus</button>
        </p>
        <p>
          Université Abdou Moumouni de Niamey Mémoire de Master 2 Informatique Fondamentale et Appliquée ·
          modèles : Naive Bayes, régression logistique, LightGBM, CatBoost, combinés par stacking · aucun texte n'est conservé.
        </p>
      </footer>

      <APropos ouvert={apropos} onFermer={() => setApropos(false)} infos={regles} />
    </div>
  );
}

function EtatApi({ infos, erreur, onReessayer }) {
  if (erreur) return <button className="etat-api hors-ligne" onClick={onReessayer} title={erreur}><span className="point" /> API hors ligne</button>;
  if (!infos) return <span className="etat-api"><span className="point" /> Connexion…</span>;
  if (infos.statut !== "ok") return <span className="etat-api hors-ligne"><span className="point" /> Modèle absent</span>;
  const langues = Object.keys(infos.modeles ?? { en: true });
  const titre = langues.map((l) => {
    const t = (infos.modeles?.[l] ?? infos).performances_test;
    return t ? `Détecteur ${l.toUpperCase()} test : ${t.n} textes, ROC-AUC ${t.roc_auc.toFixed(4)}, F1 ${t.f1.toFixed(4)}` : null;
  }).filter(Boolean).join("\n");
  return (
    <span className="etat-api en-ligne" title={titre}>
      <span className="point vivant" /> En ligne <span className="mono">v{infos.version_modele} · {langues.map((l) => l.toUpperCase()).join(" + ")}</span>
    </span>
  );
}
