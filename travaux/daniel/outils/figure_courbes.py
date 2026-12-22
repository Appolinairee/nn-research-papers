"""Figure des courbes d'apprentissage du réseau (surapprentissage et stabilité).

Usage : python outils/figure_courbes.py
Lit resultats/reseau/<jeu>/historiques.json et écrit resultats/figures/courbes_apprentissage.png.
Multiclasse, graine 0 : CE simple sur l'entraînement et sur la validation, epoch par epoch,
pour la CE et la CE pondérée. Le trait vertical gris marque l'epoch retenue (meilleur F1 macro
de validation).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent.parent / "resultats"
NOMS = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "botiot": "Bot-IoT"}
PERTES = {"ce": "CE", "ce_ponderee": "CE pondérée"}
BLEU, ORANGE = "#257de0", "#f47230"          # palette validée, emplacements 1 et 2
TEXTE, TEXTE2, GRILLE = "#191919", "#666666", "#e6e6e6"

etiquettes = []
fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey="col")
for j, (jeu, nom) in enumerate(NOMS.items()):
    h = json.loads((RACINE / "reseau" / jeu / "historiques.json").read_text(encoding="utf-8"))
    for i, (perte, titre) in enumerate(PERTES.items()):
        ax = axes[i, j]
        v = h[f"multiclasse|{perte}|0"]
        ep = [e["epoch"] for e in v]
        tr = [e["ce_entrainement"] for e in v]
        va = [e["ce_validation"] for e in v]
        meilleure = max(v, key=lambda e: e["f1_macro_validation"])["epoch"]
        ax.axvline(meilleure, color="#b3b3b3", lw=1, ls="--", zorder=1)
        ax.plot(ep, tr, color=BLEU, lw=2, zorder=3, label="entraînement")
        ax.plot(ep, va, color=ORANGE, lw=2, zorder=3, label="validation")
        etiquettes.append((ax, ep[-1], tr[-1], va[-1]))
        ax.set_title(f"{nom}, {titre}", fontsize=10, color=TEXTE, loc="left")
        ax.grid(axis="y", color=GRILLE, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#cccccc")
        ax.tick_params(colors=TEXTE2, labelsize=8)
        ax.set_xlim(0, max(ep) + max(ep) * 0.18)
        if j == 0:
            ax.set_ylabel("CE simple (perte)", fontsize=9, color=TEXTE2)
        if i == 1:
            ax.set_xlabel("epoch", fontsize=9, color=TEXTE2)

# étiquettes directes en bout de ligne, écartées si les deux lignes finissent trop près
# (calculé sur l'étendue finale de l'axe, une fois les échelles partagées fixées)
for ax, x, y_tr, y_va in etiquettes:
    bas, haut = ax.get_ylim()
    proches = abs(y_tr - y_va) < 0.08 * (haut - bas)
    for y, lab, dy in ((y_tr, "entr.", -6), (y_va, "valid.", 6)):
        ax.annotate(lab, (x, y), xytext=(4, dy if proches else 0), textcoords="offset points",
                    fontsize=8, color=TEXTE2, va="center")

handles, labels = axes[0, 0].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color="#b3b3b3", lw=1, ls="--"))
labels.append("epoch retenue")
fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9)
fig.suptitle("Courbes d'apprentissage du réseau, multiclasse, graine 0", x=0.01, ha="left",
             fontsize=12, color=TEXTE)
fig.text(0.01, 0.028, "Lecture : si la courbe d'entraînement baisse pendant que celle de validation "
         "remonte, le réseau apprend par cœur (surapprentissage).", fontsize=8, color=TEXTE2)
fig.text(0.01, 0.006, "Ligne du bas : on trace la CE simple d'un réseau entraîné avec la CE pondérée ; "
         "qu'elle soit plus haute ou qu'elle oscille vient du rééquilibrage, pas du par cœur.",
         fontsize=8, color=TEXTE2)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
sortie = RACINE / "figures"
sortie.mkdir(exist_ok=True)
fig.savefig(sortie / "courbes_apprentissage.png", dpi=150, facecolor="white")
print("écrit :", sortie / "courbes_apprentissage.png")
