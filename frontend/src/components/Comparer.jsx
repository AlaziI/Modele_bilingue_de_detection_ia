import { useState } from "react";
import { analyser } from "../api.js";
import { EXEMPLES } from "../exemples.js";
import { MAX_CARACTERES, compterMots, pourcent } from "../outils.js";
import Icone from "./Icone.jsx";
import { BadgeDocument, BoutonImport, ExtractionAnimee, useImport } from "./Import.jsx";
import Resultat, { Chargement } from "./Resultat.jsx";
import ZoneTexte from "./ZoneTexte.jsx";

// Compare deux textes côte à côte (par exemple, un texte et sa version réécrite par une IA).
export default function Comparer({ regles }) {
  const [textes, setTextes] = useState(["", ""]);
  const [resultats, setResultats] = useState(null);
  const [chargement, setChargement] = useState(false);
  const [erreur, setErreur] = useState(null);
  const seuil = regles?.seuil ?? 0.5;

  const modifier = (i, v) => setTextes((t) => t.map((x, j) => (j === i ? v : x)));
  const pret = textes.every((t) => compterMots(t) >= (regles?.mots_min ?? 50) && t.length <= MAX_CARACTERES);

  async function lancer() {
    if (!pret || chargement) return;
    setChargement(true);
    setErreur(null);
    try {
      const r = await Promise.all(textes.map((t) => analyser(t, false)));
      setResultats({ r, textes });
    } catch (e) {
      setErreur(e.message);
    } finally {
      setChargement(false);
    }
  }

  return (
    <section>
      <div className="deux-colonnes">
        {["A", "B"].map((nom, i) => (
          <ZoneComparee key={nom} nom={nom} valeur={textes[i]} onChange={(v) => { modifier(i, v); setResultats(null); }}
                        onValider={lancer} regles={regles} />
        ))}
      </div>
      <div className="actions centre">
        <button className="principal" onClick={lancer} disabled={!pret || chargement}>
          <Icone nom="comparer" taille={17} /> {chargement ? "Comparaison…" : "Comparer"}
        </button>
        <button className="discret" onClick={() => { setTextes(([a, b]) => [b, a]); setResultats(null); }}
                disabled={!textes[0] && !textes[1]}>
          <Icone nom="echanger" taille={16} /> Échanger A et B
        </button>
        <button className="puce" onClick={() => { setTextes(EXEMPLES.map((e) => e.texte)); setResultats(null); }}>
          Charger les deux exemples (en anglais)
        </button>
      </div>
      {erreur && <p className="erreur" role="alert"><Icone nom="alerte" taille={16} /> {erreur}</p>}

      {chargement && <div className="deux-colonnes"><Chargement /><Chargement /></div>}
      {resultats && !chargement && (
        <>
          <Synthese r={resultats.r} seuil={seuil} />
          <div className="deux-colonnes">
            {resultats.r.map((res, i) => (
              <div key={i}>
                <h3 className="titre-colonne"><span className={`lettre lettre-${"AB"[i]}`}>{"AB"[i]}</span> Texte {"AB"[i]}</h3>
                <Resultat resultat={res} texte={resultats.textes[i]} seuil={seuil} mots_fiable={regles?.mots_fiable} compact />
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

/** Une zone de saisie de la comparaison, avec import de document (PDF, Word…). */
function ZoneComparee({ nom, valeur, onChange, onValider, regles }) {
  const imp = useImport();
  const [doc, setDoc] = useState(null);

  async function importer(fichier) {
    const d = await imp.importer(fichier);
    if (!d) return;
    // Un document long est comparé sur son début (longueur maximale d'une analyse), coupé en fin de phrase.
    let t = d.texte;
    if (t.length > MAX_CARACTERES) {
      t = t.slice(0, MAX_CARACTERES);
      t = t.slice(0, Math.max(t.lastIndexOf(". ") + 1, MAX_CARACTERES / 2));
    }
    setDoc({ ...d, texte: t });
    onChange(t);
  }

  return (
    <div className="carte">
      <div className="saisie-entete">
        <label htmlFor={`texte-${nom}`} className="titre-zone">
          <span className={`lettre lettre-${nom}`}>{nom}</span> Texte {nom}
        </label>
        <div className="outils"><BoutonImport onFichier={importer} disabled={imp.enCours} libelle="Importer" /></div>
      </div>
      {doc && doc.texte === valeur && <BadgeDocument doc={{ ...doc, sections: [] }} onRetirer={() => { setDoc(null); onChange(""); }} />}
      {imp.etat && imp.etat.phase !== "fini" && <ExtractionAnimee etat={imp.etat} onFermer={imp.effacer} />}
      <ZoneTexte id={`texte-${nom}`} valeur={valeur} onChange={onChange} onValider={onValider} onFichier={importer}
                 enAnalyse={imp.enCours} regles={regles} lignes={10} placeholder={`Texte ${nom}, ou déposez un document…`} />
    </div>
  );
}

function Synthese({ r, seuil: seuilParDefaut }) {
  const [a, b] = r.map((x) => x.probabilite_ia);
  if (a === null || b === null) return null;
  // Deux textes de langues différentes passent par deux détecteurs aux seuils différents : pas de seuil commun
  const seuils = [...new Set(r.map((x) => x.seuil ?? seuilParDefaut))];
  const seuil = seuils.length === 1 ? seuils[0] : null;
  const ecart = Math.abs(a - b);
  const plusIA = a > b ? "A" : "B";
  return (
    <div className="carte synthese">
      <p>
        {ecart < 0.05
          ? <>Les deux textes obtiennent un score proche ({pourcent(a)} et {pourcent(b)}).</>
          : <>Le <strong>texte {plusIA}</strong> est jugé plus probablement généré par IA : <strong>{pourcent(Math.max(a, b))}</strong> contre {pourcent(Math.min(a, b))}.</>}
      </p>
      <div className="echelle" role="img" aria-label={`Texte A : ${pourcent(a)}, texte B : ${pourcent(b)}`}>
        {seuil !== null && <span className="echelle-seuil" style={{ left: `${seuil * 100}%` }} title={`Seuil ${pourcent(seuil)}`} />}
        <span className="echelle-point lettre lettre-A" style={{ left: `${a * 100}%` }}>A</span>
        <span className="echelle-point lettre lettre-B" style={{ left: `${b * 100}%` }}>B</span>
      </div>
      <div className="echelle-legende"><span>Humain</span><span>IA</span></div>
    </div>
  );
}
