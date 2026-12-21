"""Figures de visualisation complémentaires du mémoire (reports/figures/visu_*.png).

Calcule une fois les prédictions des deux détecteurs finaux sur leurs jeux de test (cache :
reports/visualisation_predictions.json), puis trace :
  visu_calibration_en.png       diagramme de fiabilité des quatre modèles et du stacking (test anglais)
  visu_fr_roc_confusion.png     courbe ROC et matrice de confusion du détecteur français (test)
  visu_fr_scores_seuil.png      distribution des scores et compromis du seuil (validation et test français)
  visu_fr_ngrammes.png          n-grammes les plus déterminants (explications agrégées sur le test français)
  visu_audit_raccourcis.png     évolution de la ligne de base « forme seule »
  visu_corpus_fr.png            composition du corpus francophone (générateurs × styles, longueurs)

Usage : .venv/bin/python scripts/figures_visualisation.py [--recalculer]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from detector.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402

BLEU, ORANGE, VERT, GRIS, NAVY = "#2f5bd3", "#c2410c", "#15803d", "#64748b", "#0f2a5a"
NOMS_MODELES = {"mnb": "Naive Bayes", "sgd": "SGD", "lgb": "LightGBM", "cat": "CatBoost", "stacking": "Stacking"}
STYLES = {"synthese": "Synthèse", "formel": "Formel", "etudiant": "Étudiant", "reformulation": "Reformulation",
          "fidele": "Fidèle"}
DATASET_FR = RACINE / "dataset_fr/donnees/sortie/dataset_francophone_ia_humain.parquet"
CACHE = REPORTS_DIR / "visualisation_predictions.json"
virgule = lambda v, n=3: f"{v:.{n}f}".replace(".", ",")  # noqa: E731


def predictions_anglais():
    det = joblib.load(RACINE / "models/detecteur_final.joblib")
    _, test = stratified_split(load_corpus())
    P, finale = [], []
    for debut in range(0, len(test), 1000):       # par lots, pour borner la mémoire
        X = det.vectorizer.transform(test.text.iloc[debut:debut + 1000].tolist())
        p = det.probas_modeles(X)
        P.append(p), finale.append(det.stacking(p))
    P = np.vstack(P)
    res = {nom: P[:, k].tolist() for k, nom in enumerate(["mnb", "sgd", "lgb", "cat"])}
    res["stacking"] = np.concatenate(finale).tolist()
    res["label"] = test.label.tolist()
    return res


def predictions_francais():
    det = joblib.load(RACINE / "models/detecteur_fr.joblib")
    df = pd.read_parquet(DATASET_FR)
    res = {"seuil": float(det.seuil)}
    for split in ("validation", "test"):
        part = df[df.split == split]
        sorties = det.predire(part.text.tolist())
        res[split] = {"p": [r["probabilite_ia"] for r in sorties], "label": part.label.tolist(),
                      "style": part.prompt_type.tolist(), "generateur": part.generator_model.tolist()}
    # Explications agrégées sur le test : somme des contributions de chaque n-gramme sur les 150 textes
    total, textes = defaultdict(float), defaultdict(int)
    for texte in df[df.split == "test"].text:
        ex = det.expliquer(det.preparer(texte), k=10)
        for n in ex["vers_ia"] + ex["vers_humain"]:
            total[n["ngramme"]] += n["contribution"]
            textes[n["ngramme"]] += 1
    res["ngrammes"] = [{"ngramme": g, "contribution": total[g], "textes": textes[g]} for g in total]
    return res


def charger(recalculer: bool):
    if CACHE.exists() and not recalculer:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    donnees = {"anglais": predictions_anglais(), "francais": predictions_francais()}
    CACHE.write_text(json.dumps(donnees, ensure_ascii=False), encoding="utf-8")
    return donnees


def figure_calibration(en):
    y = np.array(en["label"])
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    bords = np.linspace(0, 1, 11)
    couleurs = {"mnb": "#7c3aed", "sgd": BLEU, "lgb": VERT, "cat": "#b45309", "stacking": ORANGE}
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1, label="calibration parfaite")
    for nom in ["mnb", "sgd", "lgb", "cat", "stacking"]:
        p = np.array(en[nom])
        idx = np.clip(np.digitize(p, bords) - 1, 0, 9)
        garde = [b for b in range(10) if (idx == b).sum() >= 5]   # intervalles d'au moins 5 textes
        x = [p[idx == b].mean() for b in garde]
        f = [y[idx == b].mean() for b in garde]
        n = np.array([(idx == b).sum() for b in garde])
        ax.plot(x, f, lw=2.4 if nom == "stacking" else 1.2, color=couleurs[nom], label=NOMS_MODELES[nom])
        ax.scatter(x, f, s=8 + 60 * np.sqrt(n / n.max()), color=couleurs[nom], zorder=3)
    ax.set_xlabel("probabilité IA prédite (moyenne par intervalle)"), ax.set_ylabel("proportion réelle de textes IA")
    ax.set_title("Diagramme de fiabilité (taille des points : effectif)", fontsize=10), ax.legend(fontsize=8, frameon=False), ax.grid(alpha=.3)
    extremes = [((np.array(en[n]) < 0.01) | (np.array(en[n]) > 0.99)).mean() * 100 for n in ["mnb", "lgb", "sgd", "cat", "stacking"]]
    noms = ["Naive Bayes", "LightGBM", "SGD", "CatBoost", "Stacking"]
    axh.barh(noms[::-1], extremes[::-1], color=["#7c3aed", VERT, BLEU, "#b45309", ORANGE][::-1])
    for i, v in enumerate(extremes[::-1]):
        axh.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=8)
    axh.set_xlim(0, 110), axh.set_xlabel("part des probabilités < 0,01 ou > 0,99 (%)")
    axh.set_title("Probabilités extrêmes", fontsize=10), axh.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_calibration_en.png", dpi=170)
    plt.close(fig)


def figure_roc_confusion(fr):
    t = fr["test"]
    y, p, seuil = np.array(t["label"]), np.array(t["p"]), fr["seuil"]
    fig, (ax, axc) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    fpr, tpr, s = roc_curve(y, p)
    ax.plot(fpr, tpr, color=BLEU, lw=2, label=f"détecteur français (AUC {virgule(roc_auc_score(y, p))})")
    for un in sorted(set(t["generateur"]) - {"humain"}):
        m = (np.array(t["generateur"]) == un) | (y == 0)
        nom = "Claude Opus 5.5" if "claude" in un else "Llama 3.2 3B"
        f2, t2, _ = roc_curve(y[m], p[m])
        ax.plot(f2, t2, lw=1, ls="--", color=ORANGE if "claude" in un else VERT,
                label=f"{nom} (AUC {virgule(roc_auc_score(y[m], p[m]))})")
    k = np.argmin(np.abs(s - seuil))
    ax.plot(fpr[k], tpr[k], "o", color=NAVY, ms=7, label=f"seuil retenu ({virgule(seuil, 2)})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls=":", lw=1)
    ax.set_xlabel("taux de faux positifs (humains accusés)"), ax.set_ylabel("taux de vrais positifs (IA détectés)")
    ax.set_title("Courbe ROC 150 textes de thèses jamais vues", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False), ax.grid(alpha=.3)
    cm = confusion_matrix(y, (p >= seuil).astype(int))
    axc.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
    for i in range(2):
        for j in range(2):
            axc.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, weight="bold",
                     color="white" if cm[i, j] > cm.max() * .6 else NAVY)
    axc.set_xticks([0, 1], ["prédit humain", "prédit IA"]), axc.set_yticks([0, 1], ["humain", "IA"])
    axc.set_title(f"Matrice de confusion (seuil {virgule(seuil, 2)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_fr_roc_confusion.png", dpi=170)
    plt.close(fig)
    return cm


def figure_scores_seuil(fr):
    t, v, seuil = fr["test"], fr["validation"], fr["seuil"]
    y, p = np.array(t["label"]), np.array(t["p"])
    fig, (ax, axs) = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.linspace(0, 1, 21)
    ax.hist(p[y == 0], bins=bins, color=VERT, alpha=.75, label="textes humains")
    ax.hist(p[y == 1], bins=bins, color=ORANGE, alpha=.65, label="textes IA")
    ax.axvline(seuil, color=NAVY, lw=1.6, label=f"seuil retenu ({virgule(seuil, 2)})")
    ax.axvline(0.32, color=GRIS, lw=1.2, ls="--", label="seuil du F1 maximal (0,32)")
    ax.set_xlabel("probabilité IA estimée"), ax.set_ylabel("nombre de textes (test)")
    ax.set_title("Distribution des scores sur le test", fontsize=10), ax.legend(fontsize=7.5, frameon=False)
    seuils = np.linspace(0, 1, 201)
    for part, style, nom in ((v, "--", "validation"), (t, "-", "test")):
        yy, pp = np.array(part["label"]), np.array(part["p"])
        axs.plot(seuils, [(pp[yy == 0] >= s).mean() * 100 for s in seuils], color=ORANGE, ls=style,
                 label=f"humains accusés à tort ({nom})")
        axs.plot(seuils, [(pp[yy == 1] >= s).mean() * 100 for s in seuils], color=BLEU, ls=style,
                 label=f"textes IA détectés ({nom})")
    axs.axvline(seuil, color=NAVY, lw=1.4), axs.axvline(0.32, color=GRIS, lw=1, ls="--")
    axs.axhline(5, color=GRIS, lw=.8, ls=":")
    axs.text(0.99, 6, "cible : 5 % de faux positifs", ha="right", fontsize=7.5, color=GRIS)
    axs.set_xlabel("seuil de décision"), axs.set_ylabel("%")
    axs.set_title("Compromis du seuil", fontsize=10), axs.legend(fontsize=7, frameon=False), axs.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_fr_scores_seuil.png", dpi=170)
    plt.close(fig)


def figure_ngrammes(fr, n=12):
    ng = sorted(fr["ngrammes"], key=lambda d: d["contribution"])
    humain, ia = ng[:n][::-1], ng[-n:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, liste, couleur, titre in ((axes[0], ia, ORANGE, "Vers « IA »"), (axes[1], humain, VERT, "Vers « humain »")):
        noms = [f"« {d['ngramme'].strip()} »" for d in liste]
        vals = [abs(d["contribution"]) for d in liste]
        ax.barh(range(len(liste)), vals, color=couleur)
        ax.set_yticks(range(len(liste)), noms, fontsize=8.5)
        for i, d in enumerate(liste):
            ax.text(vals[i], i, f"  {d['textes']} textes", va="center", fontsize=7, color=GRIS)
        ax.set_xlim(0, max(vals) * 1.35)
        ax.set_title(titre, fontsize=10, color=couleur), ax.set_xlabel("contribution cumulée (modèle SGD)")
        ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_fr_ngrammes.png", dpi=170)
    plt.close(fig)


def figure_audit():
    etapes = ["311 premières paires\n(4 styles)", "proportion de\nparenthèses seule", "100 paires\nstyle « fidèle »",
              "dataset final", "dataset final,\nchiffres normalisés"]
    vals, couleurs = [0.934, 0.905, 0.700, 0.822, 0.785], [ORANGE, ORANGE, VERT, GRIS, GRIS]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(5), vals, color=couleurs, width=.6)
    for i, val in enumerate(vals):
        ax.text(i, val + .01, virgule(val), ha="center", fontsize=9)
    ax.axhline(0.5, color=GRIS, ls=":", lw=1), ax.text(-0.4, .51, "hasard", fontsize=7.5, color=GRIS, ha="left")
    ax.axhline(0.937, color=BLEU, lw=1.2, ls="--")
    ax.text(4.4, .945, "détecteur français (0,937)", fontsize=7.5, color=BLEU, ha="right")
    ax.set_xticks(range(5), etapes, fontsize=8), ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("ROC-AUC de la ligne de base\n(9 indices de forme)"), ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_audit_raccourcis.png", dpi=170)
    plt.close(fig)


def figure_corpus_fr():
    df = pd.read_parquet(DATASET_FR)
    ia = df[df.label == 1]
    gens = {"claude": "Claude Opus 5.5", "ollama": "Llama 3.2 3B"}
    fig, (ax, axl) = plt.subplots(1, 2, figsize=(10, 4))
    styles = list(STYLES)
    bas = np.zeros(len(styles))
    for cle, nom in gens.items():
        n = np.array([((ia.prompt_type == s) & ia.generator_model.str.contains(cle)).sum() for s in styles])
        ax.bar([STYLES[s] for s in styles], n, bottom=bas, color=ORANGE if cle == "claude" else VERT, label=nom)
        bas += n
    for i, total in enumerate(bas):
        ax.text(i, total + 1, int(total), ha="center", fontsize=8)
    ax.set_ylabel("textes IA"), ax.set_title("Textes générés par style et par générateur", fontsize=10)
    ax.set_ylim(0, 135), ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2), ax.grid(axis="y", alpha=.3)
    ax.tick_params(axis="x", labelsize=8)
    bins = np.arange(100, 650, 25)
    axl.hist(df[df.label == 0].word_count, bins=bins, color=VERT, alpha=.7,
             label=f"humains (moyenne {df[df.label == 0].word_count.mean():.0f} mots)")
    axl.hist(ia.word_count, bins=bins, color=ORANGE, alpha=.6, label=f"IA (moyenne {ia.word_count.mean():.0f} mots)")
    axl.set_xlabel("nombre de mots"), axl.set_ylabel("textes")
    axl.set_title("Longueur des textes (498 paires)", fontsize=10), axl.legend(fontsize=8, frameon=False)
    axl.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_corpus_fr.png", dpi=170)
    plt.close(fig)


def lire(nom):
    chemin = REPORTS_DIR / nom
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None


def figure_ablation(ab):
    variantes = [("brut", "textes bruts"), ("sans_sauts_de_ligne", "sans retours\nà la ligne"),
                 ("mise_en_page_neutre", "mise en page\nneutralisée"),
                 ("mise_en_page_neutre_et_chiffres", "mise en page neutre,\nchiffres normalisés")]
    series = [("detecteur", "détecteur (tous styles)", BLEU), ("style_fidele", "détecteur, style « fidèle »", ORANGE),
              ("ligne_de_base", "ligne de base « forme seule »", GRIS)]
    x, l = np.arange(len(variantes)), 0.26
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, (cle, nom, couleur) in enumerate(series):
        vals = [ab[v][cle] for v, _ in variantes]
        ax.bar(x + (j - 1) * l, vals, l, color=couleur, label=nom)
        for xi, v in zip(x + (j - 1) * l, vals):
            ax.text(xi, v + .006, virgule(v), ha="center", fontsize=7.5)
    ax.set_xticks(x, [n for _, n in variantes], fontsize=8.5), ax.set_ylim(0.7, 1.0)
    ax.set_ylabel("ROC-AUC (validation croisée\npar thèse)"), ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_ablation_mise_en_page.png", dpi=170)
    plt.close(fig)


def figure_modeles(en, p13):
    y = np.array(en["label"])
    noms = ["mnb", "sgd", "lgb", "cat", "stacking"]
    auc_en = [roc_auc_score(y, en[n]) for n in noms]
    auc_fr = [p13["validation_croisee"]["par_modele"][n] for n in noms[:4]] + [p13["validation_croisee"]["roc_auc"]]
    couleurs = ["#7c3aed", BLEU, VERT, "#b45309", ORANGE]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, vals, titre, bas in ((a1, auc_en, "Anglais test (8 974 textes)", 0.99),
                                 (a2, auc_fr, "Français validation croisée par thèse", 0.80)):
        ax.bar([NOMS_MODELES[n] for n in noms], vals, color=couleurs, width=.6)
        for i, v in enumerate(vals):
            ax.text(i, v + (1 - bas) * .01, virgule(v, 4 if bas > .9 else 3), ha="center", fontsize=8)
        ax.set_ylim(bas, 1.0 if bas > .9 else 0.97), ax.set_title(titre, fontsize=10)
        ax.set_ylabel("ROC-AUC"), ax.grid(axis="y", alpha=.3), ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_modeles_ensemble.png", dpi=170)
    plt.close(fig)


def figure_plis_bilingue(p14):
    m = p14["modeles"]
    series = [("A", "français seul", NAVY), ("C_demi", "bilingue (+1 500 anglais)", BLEU),
              ("C", "bilingue (+3 000 anglais)", "#93c5fd")]
    plis = np.arange(1, len(m["A"]["francais_plis"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=False)
    for ax, cle_plis, titre in ((a1, "francais_plis", "Français, tous styles"), (a2, "fidele_plis", "Français, style « fidèle »")):
        l = 0.26
        for j, (cle, nom, couleur) in enumerate(series):
            vals = m[cle][cle_plis]
            ax.bar(plis + (j - 1) * l, vals, l, color=couleur, label=nom)
        for k in range(len(plis)):
            a, c = m["A"][cle_plis][k], m["C"][cle_plis][k]
            ax.text(plis[k], max(a, c) + .012, "✓" if a > c else "✗", ha="center", fontsize=10,
                    color=VERT if a > c else ORANGE)
        bas = min(min(m[c][cle_plis]) for c, _, _ in series)
        ax.set_ylim(max(0.5, bas - .05), 1.0), ax.set_xticks(plis, [f"pli {k}" for k in plis])
        ax.set_title(titre, fontsize=10), ax.set_ylabel("ROC-AUC"), ax.grid(axis="y", alpha=.3)
    poignees, libelles = a1.get_legend_handles_labels()
    fig.legend(poignees, libelles + [], fontsize=8.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.055, "✓ / ✗ : le modèle français seul fait mieux / moins bien que le bilingue (+3 000 anglais) sur ce pli",
             ha="center", fontsize=8, color=GRIS)
    t = p14.get("test_des_signes", {})
    fig.suptitle(f"Modèle spécialisé meilleur que le bilingue (+3 000) dans {t.get('plis_gagnes_par_le_specialise', '?')} "
                 f"plis sur {t.get('plis', '?')} (test des signes, p = {virgule(t.get('p_unilateral', float('nan')), 3)})",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGURES_DIR / "visu_bilingue_plis.png", dpi=170)
    plt.close(fig)


def figure_courbe_apprentissage(p15):
    r = p15["resultats"]
    n = [d["textes_entrainement_moyen"] for d in r]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    auc = [d["roc_auc"] for d in r]
    mini = [min(d["roc_auc_plis"]) for d in r]
    maxi = [max(d["roc_auc_plis"]) for d in r]
    a1.fill_between(n, mini, maxi, color=BLEU, alpha=.15, label="étendue des 5 plis")
    a1.plot(n, auc, "o-", color=BLEU, lw=2, label="détecteur (stacking)")
    for xi, v, d in zip(n, auc, r):
        a1.text(xi, v + .006, f"{virgule(v)}\n({d['fraction']:.0%})".replace("%", " %"), ha="center", fontsize=7.5)
    a1.set_xlabel("textes d'entraînement par pli (moyenne)"), a1.set_ylabel("ROC-AUC (validation croisée par thèse)")
    a1.set_title("Courbe d'apprentissage", fontsize=10), a1.legend(fontsize=8, frameon=False, loc="lower right")
    a1.grid(alpha=.3)
    couleurs = {"mnb": "#7c3aed", "sgd": BLEU, "lgb": VERT, "cat": "#b45309"}
    for nom, couleur in couleurs.items():
        a2.plot(n, [d["par_modele"][nom] for d in r], "o-", color=couleur, lw=1.3, ms=4, label=NOMS_MODELES[nom])
    a2.plot(n, auc, "o-", color=ORANGE, lw=2.2, label="Stacking")
    a2.set_xlabel("textes d'entraînement par pli (moyenne)"), a2.set_ylabel("ROC-AUC")
    a2.set_title("Par modèle de l'ensemble", fontsize=10), a2.legend(fontsize=8, frameon=False), a2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "visu_courbe_apprentissage.png", dpi=170)
    plt.close(fig)


def main():
    d = charger("--recalculer" in sys.argv)
    en, fr = d["anglais"], d["francais"]
    figure_calibration(en)
    cm = figure_roc_confusion(fr)
    figure_scores_seuil(fr)
    figure_ngrammes(fr)
    figure_audit()
    figure_corpus_fr()
    figure_ablation(lire("phase13b_ablation_mise_en_page.json"))
    figure_modeles(en, lire("phase13_detecteur_fr.json"))
    p14, p15 = lire("phase14_bilingue.json"), lire("phase15_courbe_apprentissage.json")
    if p14 and "francais_plis" in p14["modeles"]["A"]:
        figure_plis_bilingue(p14)
    if p15:
        figure_courbe_apprentissage(p15)
    y = np.array(en["label"])
    print(f"anglais : {len(y)} textes, AUC stacking {roc_auc_score(y, en['stacking']):.4f}")
    print(f"français : AUC test {roc_auc_score(fr['test']['label'], fr['test']['p']):.4f}, "
          f"matrice de confusion {cm.tolist()}")


if __name__ == "__main__":
    main()
