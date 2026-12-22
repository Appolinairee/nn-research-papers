"""Rassemble les résultats des trois jeux dans des tableaux communs.

Usage : python outils/agreger.py
Lit resultats/<jeu>/resultats.csv et par_classe.csv, écrit resultats/TABLEAUX.md
et resultats/commun_*.csv. Moyenne sur les graines pour SMOTE, avec l'écart type
le plus grand observé entre graines.
"""
from pathlib import Path
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent / "resultats"
NOMS = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "botiot": "Bot-IoT"}
VARIANTES = ["standard", "ponderation", "smote"]


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def tableau_md(df, index, colonnes, titre):
    lignes = [f"### {titre}", "", "| " + " | ".join(index + colonnes) + " |",
              "|" + "---|" * (len(index) + len(colonnes))]
    for _, r in df.iterrows():
        lignes.append("| " + " | ".join([str(r[c]) for c in index]
                                         + [pct(r[c]) for c in colonnes]) + " |")
    return "\n".join(lignes) + "\n"


def main():
    g, c = [], []
    for jeu in NOMS:
        d = RACINE / jeu
        if (d / "resultats.csv").exists():
            g.append(pd.read_csv(d / "resultats.csv"))
            c.append(pd.read_csv(d / "par_classe.csv"))
    g, c = pd.concat(g), pd.concat(c)
    cles = ["jeu", "tache", "modele", "variante"]
    mesures = ["accuracy", "precision_macro", "rappel_macro", "f1_macro",
               "taux_fausses_alertes", "taux_detection"]
    moy = g.groupby(cles)[mesures].mean().reset_index()
    disp = g[g.variante == "smote"].groupby(cles)[mesures].std().max(axis=1).max()
    moy["variante"] = pd.Categorical(moy["variante"], VARIANTES, ordered=True)
    moy["jeu"] = pd.Categorical(moy["jeu"], list(NOMS), ordered=True)
    moy = moy.sort_values(cles)
    moy.to_csv(RACINE / "commun_global.csv", index=False)

    rap = c.groupby(cles + ["classe"])["rappel"].mean().reset_index()
    rap.to_csv(RACINE / "commun_rappel_par_classe.csv", index=False)

    sortie = ["# Tableaux communs, tests classiques", "",
              "Valeurs en pourcentage. SMOTE : moyenne de 3 graines (plus grand écart type "
              f"observé entre graines, toutes mesures confondues : {100 * disp:.2f} point).", ""]
    for tache in ["binaire", "multiclasse"]:
        t = moy[moy.tache == tache].copy()
        t["jeu"] = t["jeu"].map(NOMS)
        sortie.append(tableau_md(t, ["jeu", "modele", "variante"], mesures,
                                 f"Mesures globales, {tache}"))
    for jeu in NOMS:
        r = rap[(rap.jeu == jeu) & (rap.tache == "multiclasse")]
        if r.empty:
            continue
        piv = r.pivot_table(index=["modele", "variante"], columns="classe",
                            values="rappel").reset_index()
        piv["variante"] = pd.Categorical(piv["variante"], VARIANTES, ordered=True)
        piv = piv.sort_values(["modele", "variante"])
        classes = [k for k in piv.columns if k not in ("modele", "variante")]
        sortie.append(tableau_md(piv, ["modele", "variante"], classes,
                                 f"Rappel par classe, multiclasse, {NOMS[jeu]}"))
    (RACINE / "TABLEAUX.md").write_text("\n".join(sortie), encoding="utf-8")
    print("écrit :", RACINE / "TABLEAUX.md")


if __name__ == "__main__":
    main()
