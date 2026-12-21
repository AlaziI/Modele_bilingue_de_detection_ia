import { useState } from "react";
import { analyser } from "../api.js";
import { EXEMPLES } from "../exemples.js";
import { FORMATS_LISIBLES, MAX_CARACTERES, compterMots } from "../outils.js";
import Icone from "./Icone.jsx";
import { BadgeDocument, BoutonImport, ExtractionAnimee, useImport } from "./Import.jsx";
import PipelineAnime, { ResumePipeline } from "./Pipeline.jsx";
import Resultat, { Guide } from "./Resultat.jsx";
import Sections from "./Sections.jsx";
import { BoutonRapport } from "./Rapport.jsx";
import ZoneTexte from "./ZoneTexte.jsx";

// Saisie à gauche (texte collé ou document importé), analyse animée puis résultat à droite.
export default function Analyser({ regles }) {
  const [texte, setTexte] = useState("");
  const [doc, setDoc] = useState(null);              // document importé (PDF, Word…)
  const [reponse, setReponse] = useState(null);      // réponse de l'API, en cours d'animation
  const [resultat, setResultat] = useState(null);    // { resultat, texte } : texte figé au moment de l'analyse
  const [chargement, setChargement] = useState(false);
  const [erreur, setErreur] = useState(null);
  const imp = useImport();

  const n = compterMots(texte);
  const pret = n >= (regles?.mots_min ?? 50) && texte.length <= MAX_CARACTERES;
  const modifie = resultat && resultat.texte !== texte;
  const exemple = EXEMPLES.find((ex) => ex.texte === texte);
  const parSections = doc?.sections.length > 0 && doc.texte === texte;

  async function lancer() {
    if (!pret || chargement) return;
    setChargement(true);
    setErreur(null);
    setReponse(null);
    if (window.matchMedia("(max-width: 959px)").matches)
      document.getElementById("colonne-resultat")?.scrollIntoView({ behavior: "smooth" });
    try {
      const r = await analyser(texte, true, true);
      setReponse({ r, texte });                       // l'animation prend le relais (voir PipelineAnime)
    } catch (e) {
      setErreur(e.message);
      setChargement(false);
    }
  }

  function finAnimation() {
    setResultat({ resultat: reponse.r, texte: reponse.texte });
    setReponse(null);
    setChargement(false);
  }

  async function importer(fichier) {
    setErreur(null);
    setResultat(null);
    const d = await imp.importer(fichier);
    if (d) {
      setDoc({ ...d, fichier });   // fichier d'origine : rendu surligné avec le rapport (« Inclure les détails »)
      setTexte(d.texte);
    }
  }

  function effacer() {
    setTexte("");
    setDoc(null);
    setResultat(null);
    imp.effacer();
  }

  async function coller() {
    try { setTexte(await navigator.clipboard.readText()); setDoc(null); } catch { /* permission refusée : rien à faire */ }
  }

  return (
    <section className="deux-zones">
      <div className="carte saisie">
        <div className="saisie-entete">
          <label htmlFor="texte-analyse" className="titre-zone">Texte à analyser</label>
          <div className="outils">
            <BoutonImport onFichier={importer} disabled={imp.enCours || chargement} />
            <button className="discret" onClick={coller} title="Coller depuis le presse-papiers">
              <Icone nom="coller" taille={16} /> Coller
            </button>
            {texte && (
              <button className="discret" onClick={effacer} title="Effacer le texte">
                <Icone nom="effacer" taille={16} /> Effacer
              </button>
            )}
          </div>
        </div>
        {doc && doc.texte === texte && <BadgeDocument doc={doc} onRetirer={effacer} />}
        {imp.etat && imp.etat.phase !== "fini" && <ExtractionAnimee etat={imp.etat} onFermer={imp.effacer} />}
        <ZoneTexte id="texte-analyse" valeur={texte} onChange={(v) => { setTexte(v); }} onValider={lancer} regles={regles}
                   enAnalyse={chargement || imp.enCours} onFichier={importer} masquerTropLong={parSections}
                   placeholder={`Collez ici le texte à analyser, ou déposez un document (${FORMATS_LISIBLES})…`} />
        <div className="actions">
          <button className="principal" onClick={lancer} disabled={!pret || chargement}>
            <Icone nom="analyser" taille={17} /> {chargement ? "Analyse…" : "Analyser"}
          </button>
          <span className="raccourci"><kbd>Ctrl</kbd> + <kbd>Entrée</kbd></span>
          <span className="exemples">
            Exemples :
            {EXEMPLES.map((ex) => (
              <button key={ex.nom} className="puce" title={`${ex.sujet} : ${ex.description}`}
                      onClick={() => { setTexte(ex.texte); setDoc(null); setResultat(null); setErreur(null); }}>
                {ex.nom}
              </button>
            ))}
          </span>
        </div>
        {exemple && (
          <p className="bandeau-exemple">
            <Icone nom="info" taille={15} />
            <span><strong>Exemple chargé : {exemple.nom}.</strong> Sujet : « {exemple.sujet} » {exemple.description}</span>
          </p>
        )}
        {doc?.tronque && doc.texte === texte && (
          <p className="bandeau-info">Le document a été tronqué à {MAX_CARACTERES.toLocaleString("fr-FR")} caractères.</p>
        )}
        {erreur && <p className="erreur" role="alert"><Icone nom="alerte" taille={16} /> {erreur}</p>}
      </div>

      <div id="colonne-resultat" className="colonne-resultat" aria-live="polite">
        {parSections ? <Sections key={doc.nom + doc.n_mots} doc={doc} regles={regles} />
          : chargement ? <PipelineAnime reponse={reponse?.r} seuil={reponse?.r?.seuil ?? regles?.seuil ?? 0.5} onFini={finAnimation} />
          : resultat ? (
            <>
              {modifie && (
                <p className="bandeau-info">
                  Le texte a changé depuis l'analyse.{" "}
                  <button className="lien" onClick={lancer} disabled={!pret}>Analyser à nouveau</button>
                </p>
              )}
              <Resultat resultat={resultat.resultat} texte={resultat.texte} seuil={regles?.seuil ?? 0.5}
                        mots_fiable={regles?.mots_fiable} />
              <ResumePipeline details={resultat.resultat.details} />
              {resultat.resultat.probabilite_ia !== null && (
                <div className="actions-resultat">
                  <BoutonRapport source={doc && doc.texte === resultat.texte ? doc : { nom: "Texte saisi" }}
                                 fichier={doc && doc.texte === resultat.texte ? doc.fichier : null}
                                 sections={[resultat.texte]} resultats={[resultat.resultat]} />
                </div>
              )}
            </>
          ) : <Guide regles={regles} />}
      </div>
    </section>
  );
}
