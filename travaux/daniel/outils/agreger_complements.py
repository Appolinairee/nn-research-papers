"""Tableaux des deux compléments : réglage de C et réseau de neurones (plan 2 × 2).

Usage : python outils/agreger_complements.py [dossier_resultats]
Par défaut, dossier_resultats = resultats/. On y attend :
- <jeu>/resultats.csv                 (grille, C = 1, pour comparaison)
- reglage_c/<jeu>/validation.csv et resultats.csv
- reseau/<jeu>/resultats.csv et par_classe.csv
Écrit <dossier_resultats>/COMPLEMENTS.md. Valeurs en pourcentage.
"""
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "resultats"
NOMS = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "botiot": "Bot-IoT"}
VARIANTES = ["standard", "ponderation", "smote"]
PERTES = ["ce", "ce_ponderee", "focale", "focale_ponderee"]


def lire(chemin):
    return pd.read_csv(chemin) if chemin.exists() else None


def p(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def ecart(x):
    return "" if pd.isna(x) else f"{100 * x:+.1f}"


def tableau(entetes, lignes):
    sortie = ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)]
    sortie += ["| " + " | ".join(str(v) for v in l) + " |" for l in lignes]
    return "\n".join(sortie) + "\n"


def partie_reglage(sortie):
    sortie += ["## 1. Réglage de C (LinearSVC)", "",
               "C choisi sur la validation (meilleur F1 macro), puis mesure unique sur le test. "
               "« C = 1 » reprend la grille par défaut. SMOTE : moyenne de 3 graines.", ""]
    for jeu, nom in NOMS.items():
        val = lire(RACINE / "reglage_c" / jeu / "validation.csv")
        reg = lire(RACINE / "reglage_c" / jeu / "resultats.csv")
        gri = lire(RACINE / jeu / "resultats.csv")
        if val is None or reg is None:
            sortie += [f"### {nom}", "", "Résultats absents.", ""]
            continue
        sortie += [f"### {nom}", "", "F1 macro de validation selon C :", ""]
        lignes = []
        for (tache, var), d in val.groupby(["tache", "variante"], sort=False):
            d = d.sort_values("C")
            lignes.append([tache, var] + [p(v) + ("" if c else " ⚠") for v, c in
                                          zip(d.f1_macro, d.converge)])
        sortie.append(tableau(["tâche", "variante"] + [f"C = {c:g}" for c in sorted(val.C.unique())],
                              lignes))
        sortie += ["⚠ : non convergé (5 000 itérations).", "", "Sur le test :", ""]
        lignes = []
        r = reg.groupby(["tache", "variante"], sort=False).agg(
            C=("C", "first"), f1=("f1_macro", "mean"), fa=("taux_fausses_alertes", "mean"),
            rm=("rappel_macro", "mean")).reset_index()
        for _, x in r.iterrows():
            ref = None
            if gri is not None:
                ref = gri[(gri.tache == x.tache) & (gri.modele == "LinearSVC")
                          & (gri.variante == x.variante)][
                    ["f1_macro", "taux_fausses_alertes", "rappel_macro"]].mean()
            lignes.append([x.tache, x.variante, f"{x.C:g}",
                           p(ref.f1_macro) if ref is not None else "", p(x.f1),
                           ecart(x.f1 - ref.f1_macro) if ref is not None else "",
                           p(ref.taux_fausses_alertes) if ref is not None else "", p(x.fa)])
        sortie.append(tableau(["tâche", "variante", "C retenu", "F1 macro (C = 1)",
                               "F1 macro (C retenu)", "écart", "fausses alertes (C = 1)",
                               "fausses alertes (C retenu)"], lignes))
    return sortie


def partie_reseau(sortie):
    sortie += ["## 2. Réseau de neurones : plan 2 × 2", "",
               "Moyenne ± écart type sur 3 graines. `ce` : γ = 0, poids de l'article ; "
               "`ce_ponderee` : γ = 0, classes rééquilibrées ; `focale` : γ = 2, α = 0,25 comme "
               "l'article ; `focale_ponderee` : γ = 2, classes rééquilibrées.", ""]
    for jeu, nom in NOMS.items():
        res = lire(RACINE / "reseau" / jeu / "resultats.csv")
        cls = lire(RACINE / "reseau" / jeu / "par_classe.csv")
        gri = lire(RACINE / jeu / "resultats.csv")
        if res is None:
            sortie += [f"### {nom}", "", "Résultats absents.", ""]
            continue
        sortie += [f"### {nom}", ""]
        lignes = []
        for tache in ["binaire", "multiclasse"]:
            for perte in PERTES:
                d = res[(res.tache == tache) & (res.variante == perte)]
                if d.empty:
                    continue
                lignes.append([tache, perte,
                               f"{p(d.f1_macro.mean())} ± {100 * d.f1_macro.std():.1f}",
                               p(d.rappel_macro.mean()), p(d.taux_fausses_alertes.mean()),
                               p(d.taux_detection.mean()), f"{d.epoch_retenue.mean():.0f}"])
            if gri is not None:
                m = gri[(gri.tache == tache) & (gri.modele == "LinearSVC")]
                meilleur = m.groupby("variante")[["f1_macro", "rappel_macro",
                                                   "taux_fausses_alertes",
                                                   "taux_detection"]].mean()
                v = meilleur.f1_macro.idxmax()
                b = meilleur.loc[v]
                lignes.append([tache, f"*LinearSVC {v} (repère)*", p(b.f1_macro),
                               p(b.rappel_macro), p(b.taux_fausses_alertes),
                               p(b.taux_detection), ""])
        sortie.append(tableau(["tâche", "fonction de coût", "F1 macro", "rappel macro",
                               "fausses alertes", "détection", "epoch retenue"], lignes))
        # effets séparés de γ et du rééquilibrage (sur le F1 macro moyen)
        f1 = res.groupby(["tache", "variante"]).f1_macro.mean()
        lignes = []
        for tache in ["binaire", "multiclasse"]:
            try:
                ce, cep, fo, fop = (f1[(tache, k)] for k in PERTES)
            except KeyError:
                continue
            lignes.append([tache, ecart(fo - ce), ecart(fop - cep), ecart(cep - ce),
                           ecart(fop - fo)])
        sortie += ["Effets séparés sur le F1 macro (en points) :", ""]
        sortie.append(tableau(["tâche", "γ sans rééquilibrage (focale − ce)",
                               "γ avec rééquilibrage (focale_ponderee − ce_ponderee)",
                               "rééquilibrage avec γ = 0 (ce_ponderee − ce)",
                               "rééquilibrage avec γ = 2 (focale_ponderee − focale)"], lignes))
        if cls is not None:
            r = cls[cls.tache == "multiclasse"].groupby(["variante", "classe"]).rappel.mean()
            piv = r.unstack("classe").reindex(PERTES)
            sortie += ["Rappel par classe, multiclasse :", ""]
            sortie.append(tableau(["fonction de coût"] + list(piv.columns),
                                  [[k] + [p(v) for v in piv.loc[k]] for k in piv.index]))
    return sortie


def main():
    sortie = ["# Compléments : réglage de C et réseau de neurones", "",
              "Valeurs en pourcentage. Produit par `outils/agreger_complements.py`.", ""]
    sortie = partie_reglage(sortie)
    sortie = partie_reseau(sortie)
    (RACINE / "COMPLEMENTS.md").write_text("\n".join(sortie), encoding="utf-8")
    print("écrit :", RACINE / "COMPLEMENTS.md")


if __name__ == "__main__":
    main()
