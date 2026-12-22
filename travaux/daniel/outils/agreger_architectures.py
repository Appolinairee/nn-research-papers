"""Agrège les résultats de notebooks/architectures.py en tableaux lisibles.

Usage : python outils/agreger_architectures.py
Lit resultats/architectures/<jeu>/resultats.csv (les jeux présents) et
resultats/article_exactitude.csv (tableaux 6 et 7 de l'article). Écrit
resultats/ARCHITECTURES.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
RES = RACINE / "resultats"
JEUX = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "botiot": "Bot-IoT"}
ARCHIS = ["dnn1", "dnn2", "dnn3", "cnn1", "cnn2", "cnn3"]
VARIANTES = ["ce", "focale", "ce_ponderee", "ce_ajustee"]


def charger():
    morceaux = []
    for jeu in JEUX:
        f = RES / "architectures" / jeu / "resultats.csv"
        if f.exists():
            morceaux.append(pd.read_csv(f))
    if not morceaux:
        raise SystemExit("Aucun résultat dans resultats/architectures/")
    return pd.concat(morceaux, ignore_index=True)


def pct(x):
    return f"{100 * x:.1f}"


def moy_et(serie):
    return f"{100 * serie.mean():.1f} ± {100 * serie.std(ddof=1):.1f}"


def tableau(lignes, entetes):
    sortie = ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)]
    sortie += ["| " + " | ".join(str(c) for c in l) + " |" for l in lignes]
    return "\n".join(sortie)


def verdict(a, b):
    """a, b : valeurs des 3 graines. Séparés si toutes les graines de l'un dépassent l'autre."""
    if min(a) > max(b):
        return "oui, au-dessus"
    if max(a) < min(b):
        return "oui, en dessous"
    return "non"


def main():
    d = charger()
    art = pd.read_csv(RES / "article_exactitude.csv")
    md = ["# Profondeur et architecture : résultats agrégés", "",
          "Source : `notebooks/architectures.py`. Valeurs en %, moyenne ± écart type sur 3 graines.",
          "« Séparés » : toutes les graines d'une variante sont au-dessus (ou en dessous) de "
          "toutes celles de l'autre. Sinon, l'écart est dans le bruit des graines.", ""]
    for jeu, nom in JEUX.items():
        dj = d[d.jeu == jeu]
        if dj.empty:
            continue
        md += [f"## {nom}", ""]
        archis = [a for a in ARCHIS if a in set(dj.modele)]
        for tache in ["binaire", "multiclasse"]:
            dt = dj[dj.tache == tache]
            md += [f"### {nom}, {tache}", "", "**F1 macro**", ""]
            lignes = []
            for a in archis:
                da = dt[dt.modele == a]
                lignes.append([a] + [moy_et(da[da.variante == v].f1_macro) for v in VARIANTES])
            md += [tableau(lignes, ["Réseau"] + VARIANTES), ""]

            md += ["**Effet de γ (focale − ce) et comparaison avec l'article**", ""]
            lignes = []
            for a in archis:
                da = dt[dt.modele == a]
                ce, fo = da[da.variante == "ce"], da[da.variante == "focale"]
                ref = art[(art.jeu == jeu) & (art.tache == tache) & (art.modele == a)]
                art_ce = ref[ref.variante == "ce"].accuracy.iloc[0]
                art_fo = ref[ref.variante == "focale"].accuracy.iloc[0]
                lignes.append([
                    a,
                    f"{100 * (fo.f1_macro.mean() - ce.f1_macro.mean()):+.1f}",
                    verdict(fo.f1_macro.values, ce.f1_macro.values),
                    f"{100 * (fo.accuracy.mean() - ce.accuracy.mean()):+.1f}",
                    verdict(fo.accuracy.values, ce.accuracy.values),
                    f"{pct(ce.accuracy.mean())} / {pct(fo.accuracy.mean())}",
                    f"{pct(art_ce)} / {pct(art_fo)}",
                    f"{100 * (art_fo - art_ce):+.1f}",
                    f"{100 * (ce.accuracy.max() - ce.accuracy.min()):.1f}",
                ])
            md += [tableau(lignes, ["Réseau", "Écart F1 macro", "Séparés ?",
                                    "Écart exactitude", "Séparés ?",
                                    "Exactitude ce / focale (nous)",
                                    "Exactitude ce / focale (article)",
                                    "Écart article", "Étendue des graines ce (exactitude)"]), ""]

            md += ["**Rééquilibrer pendant l'entraînement ou corriger après coup**", ""]
            lignes = []
            for a in archis:
                da = dt[dt.modele == a]
                pond, aj = da[da.variante == "ce_ponderee"], da[da.variante == "ce_ajustee"]
                ce = da[da.variante == "ce"]
                lignes.append([
                    a,
                    f"{pct(ce.rappel_macro.mean())} / {pct(pond.rappel_macro.mean())} / "
                    f"{pct(aj.rappel_macro.mean())}",
                    f"{pct(ce.taux_fausses_alertes.mean())} / "
                    f"{pct(pond.taux_fausses_alertes.mean())} / "
                    f"{pct(aj.taux_fausses_alertes.mean())}",
                    f"{100 * (aj.f1_macro.mean() - pond.f1_macro.mean()):+.1f}",
                    verdict(aj.f1_macro.values, pond.f1_macro.values),
                ])
            md += [tableau(lignes, ["Réseau", "Rappel macro ce / pondérée / ajustée",
                                    "Fausses alertes ce / pondérée / ajustée",
                                    "F1 macro ajustée − pondérée", "Séparés ?"]), ""]

    # Synthèse : combien de cases où γ sépare
    md += ["## Synthèse sur toutes les cases", ""]
    lignes = []
    for jeu in JEUX:
        for tache in ["binaire", "multiclasse"]:
            for a in ARCHIS:
                da = d[(d.jeu == jeu) & (d.tache == tache) & (d.modele == a)]
                if da.empty:
                    continue
                ce, fo = da[da.variante == "ce"], da[da.variante == "focale"]
                lignes.append({"jeu": jeu, "tache": tache, "modele": a,
                               "ecart_f1": fo.f1_macro.mean() - ce.f1_macro.mean(),
                               "sep_f1": verdict(fo.f1_macro.values, ce.f1_macro.values)})
    s = pd.DataFrame(lignes)
    md += [f"- Cases comparées : {len(s)}.",
           f"- La Focal Loss est séparée au-dessus de la CE (F1 macro) dans "
           f"{(s.sep_f1 == 'oui, au-dessus').sum()} cases, en dessous dans "
           f"{(s.sep_f1 == 'oui, en dessous').sum()}, dans le bruit dans "
           f"{(s.sep_f1 == 'non').sum()}.", ""]
    par_prof = s.assign(prof=s.modele.str[-1]).groupby("prof").ecart_f1.mean() * 100
    md += ["Écart moyen focale − ce (F1 macro, points) selon la profondeur, toutes cases confondues :",
           ""] + [f"- profondeur {p} : {v:+.2f}" for p, v in par_prof.items()] + [""]

    # Contrôle : dnn3 doit retrouver reseau.py
    ctl = []
    for jeu in JEUX:
        f = RES / "reseau" / jeu / "resultats.csv"
        if not f.exists() or jeu not in d.jeu.values:
            continue
        ancien = pd.read_csv(f)
        for tache in ["binaire", "multiclasse"]:
            for v in ["ce", "focale", "ce_ponderee"]:
                a = ancien[(ancien.tache == tache) & (ancien.variante == v)].f1_macro.mean()
                n = d[(d.jeu == jeu) & (d.tache == tache) & (d.modele == "dnn3")
                      & (d.variante == v)].f1_macro.mean()
                ctl.append([JEUX[jeu], tache, v, pct(a), pct(n)])
    if ctl:
        md += ["## Contrôle : dnn3 contre l'expérience du 18/12 (même réseau, mêmes graines)", "",
               tableau(ctl, ["Jeu", "Tâche", "Variante", "F1 macro 18/12", "F1 macro ici"]), ""]

    (RES / "ARCHITECTURES.md").write_text("\n".join(md), encoding="utf-8")
    print("écrit :", RES / "ARCHITECTURES.md")


if __name__ == "__main__":
    main()
