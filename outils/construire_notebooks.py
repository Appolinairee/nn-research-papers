"""Construit un notebook Kaggle par jeu de données à partir de notebooks/tests_classiques.py.

Usage : python outils/construire_notebooks.py <nom_utilisateur_kaggle>

Le fichier source est découpé en cellules aux marqueurs « # %% » (code) et
« # %% [markdown] » (texte). Seule la ligne « JEU = ... » change d'un notebook à l'autre.
Chaque notebook va dans kaggle/<jeu>/ avec son kernel-metadata.json, prêt pour
« kaggle kernels push -p kaggle/<jeu> ».
"""
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SOURCE = RACINE / "notebooks" / "tests_classiques.py"

# Jeux de données Kaggle utilisés (miroirs publics des fichiers officiels).
JEUX = {
    "nslkdd": {"titre": "NSL-KDD", "slug": "nsl-kdd", "sources": ["hassan06/nslkdd"]},
    "unsw": {"titre": "UNSW-NB15", "slug": "unsw-nb15", "sources": ["mrwellsdavid/unsw-nb15"]},
    "botiot": {"titre": "Bot-IoT", "slug": "bot-iot", "sources": ["alagapie/bot-iot"]},
}


def cellules(texte):
    blocs = re.split(r"^# %%(.*)$", texte, flags=re.M)
    sortie = []
    for entete, corps in zip(blocs[1::2], blocs[2::2]):
        corps = corps.strip("\n")
        if "[markdown]" in entete:
            lignes = [re.sub(r"^# ?", "", l) for l in corps.splitlines()]
            sortie.append({"cell_type": "markdown", "metadata": {},
                           "source": "\n".join(lignes)})
        else:
            sortie.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": corps})
    return sortie


def main():
    utilisateur = sys.argv[1] if len(sys.argv) > 1 else "NOM_UTILISATEUR"
    texte = SOURCE.read_text(encoding="utf-8")
    for jeu, info in JEUX.items():
        t = re.sub(r'^JEU = "\w+"', f'JEU = "{jeu}"', texte, count=1, flags=re.M)
        nb = {"cells": cellules(t), "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                          "language": "python"},
                           "language_info": {"name": "python"}}}
        dossier = RACINE / "kaggle" / jeu
        dossier.mkdir(parents=True, exist_ok=True)
        nom = f"tests-classiques-{jeu}"
        (dossier / f"{nom}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        meta = {"id": f"{utilisateur}/tests-classiques-{info['slug']}",
                "title": f"Tests classiques {info['titre']}",
                "code_file": f"{nom}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": False, "enable_tpu": False,
                "enable_internet": False, "dataset_sources": info["sources"],
                "competition_sources": [], "kernel_sources": []}
        (dossier / "kernel-metadata.json").write_text(json.dumps(meta, indent=2),
                                                      encoding="utf-8")
        print("construit :", dossier / f"{nom}.ipynb")


if __name__ == "__main__":
    main()
