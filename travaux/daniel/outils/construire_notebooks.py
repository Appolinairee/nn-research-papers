"""Construit les notebooks Kaggle à partir des sources de notebooks/.

Usage : python outils/construire_notebooks.py <nom_utilisateur_kaggle>

Chaque source est découpée en cellules aux marqueurs « # %% » (code) et « # %% [markdown] »
(texte). La ligne « # %% INCLURE commun.py » est remplacée par le contenu de
notebooks/commun.py (chargement, prétraitement et mesures partagés). Seules les lignes
« JEU = ... » et « MODE = ... » changent d'un notebook à l'autre.

Trois familles :
- grille    : tests_classiques.py, MODE grille    -> kaggle/<jeu>/           (CPU)
- reglage_c : tests_classiques.py, MODE reglage_c -> kaggle/<jeu>-reglage-c/ (CPU)
- reseau    : reseau.py                           -> kaggle/<jeu>-reseau/    (GPU T4)
- architectures : architectures.py               -> kaggle/<jeu>-architectures/ (GPU T4)
Chaque dossier contient son kernel-metadata.json, prêt pour « kaggle kernels push -p <dossier> ».

Avec --py <dossier>, écrit aussi la source assemblée de chaque notebook en .py (essais locaux).
"""
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SOURCES = RACINE / "notebooks"

# Jeux de données Kaggle utilisés (miroirs publics des fichiers officiels).
JEUX = {
    "nslkdd": {"titre": "NSL-KDD", "slug": "nsl-kdd", "sources": ["hassan06/nslkdd"]},
    "unsw": {"titre": "UNSW-NB15", "slug": "unsw-nb15", "sources": ["mrwellsdavid/unsw-nb15"]},
    "botiot": {"titre": "Bot-IoT", "slug": "bot-iot", "sources": ["alagapie/bot-iot"]},
}

FAMILLES = {
    "grille": {"source": "tests_classiques.py", "mode": "grille", "gpu": False,
               "dossier": "{jeu}", "nom": "tests-classiques-{jeu}",
               "slug": "tests-classiques-{slug}", "titre": "Tests classiques {titre}"},
    "reglage_c": {"source": "tests_classiques.py", "mode": "reglage_c", "gpu": False,
                  "dossier": "{jeu}-reglage-c", "nom": "reglage-c-{jeu}",
                  "slug": "reglage-c-{slug}", "titre": "Reglage C {titre}"},
    "reseau": {"source": "reseau.py", "mode": None, "gpu": True,
               "dossier": "{jeu}-reseau", "nom": "reseau-{jeu}",
               "slug": "reseau-{slug}", "titre": "Reseau {titre}"},
    "architectures": {"source": "architectures.py", "mode": None, "gpu": True,
                      "dossier": "{jeu}-architectures", "nom": "architectures-{jeu}",
                      "slug": "architectures-{slug}", "titre": "Architectures {titre}"},
    "architectures_dnn": {"source": "architectures.py", "mode": "dnn", "gpu": True,
                          "jeux": ["botiot"], "dossier": "{jeu}-architectures-dnn",
                          "nom": "architectures-dnn-{jeu}", "slug": "architectures-dnn-{slug}",
                          "titre": "Architectures DNN {titre}"},
    "nouveaute": {"source": "architectures.py", "mode": "nouveaute", "gpu": True,
                  "jeux": ["nslkdd"], "dossier": "{jeu}-nouveaute", "nom": "nouveaute-{jeu}",
                  "slug": "nouveaute-{slug}", "titre": "Nouveaute {titre}"},
}


def assembler(nom_source, jeu, mode):
    texte = (SOURCES / nom_source).read_text(encoding="utf-8")
    commun = (SOURCES / "commun.py").read_text(encoding="utf-8")
    texte = re.sub(r"^# %% INCLURE commun\.py\s*$", lambda _: commun.rstrip("\n") + "\n",
                   texte, count=1, flags=re.M)
    texte = re.sub(r'^JEU = "\w+"', f'JEU = "{jeu}"', texte, count=1, flags=re.M)
    if mode:
        texte = re.sub(r'^MODE = "\w+"', f'MODE = "{mode}"', texte, count=1, flags=re.M)
    return texte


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
    args = sys.argv[1:]
    dossier_py = None
    if "--py" in args:
        i = args.index("--py")
        dossier_py = Path(args[i + 1])
        del args[i:i + 2]
    utilisateur = args[0] if args else "NOM_UTILISATEUR"
    for famille, f in FAMILLES.items():
        for jeu, info in JEUX.items():
            if jeu not in f.get("jeux", JEUX):
                continue
            champs = {"jeu": jeu, "slug": info["slug"], "titre": info["titre"]}
            texte = assembler(f["source"], jeu, f["mode"])
            nb = {"cells": cellules(texte), "nbformat": 4, "nbformat_minor": 5,
                  "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                              "language": "python"},
                               "language_info": {"name": "python"}}}
            dossier = RACINE / "kaggle" / f["dossier"].format(**champs)
            dossier.mkdir(parents=True, exist_ok=True)
            nom = f["nom"].format(**champs)
            (dossier / f"{nom}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
            meta = {"id": f"{utilisateur}/" + f["slug"].format(**champs),
                    "title": f["titre"].format(**champs),
                    "code_file": f"{nom}.ipynb", "language": "python", "kernel_type": "notebook",
                    "is_private": True, "enable_gpu": f["gpu"], "enable_tpu": False,
                    "enable_internet": False, "dataset_sources": info["sources"],
                    "competition_sources": [], "kernel_sources": []}
            if f["gpu"]:
                meta["machine_shape"] = "NvidiaTeslaT4"
            (dossier / "kernel-metadata.json").write_text(json.dumps(meta, indent=2),
                                                          encoding="utf-8")
            if dossier_py:
                dossier_py.mkdir(parents=True, exist_ok=True)
                (dossier_py / f"{nom}.py").write_text(texte, encoding="utf-8")
            print("construit :", dossier.relative_to(RACINE) / f"{nom}.ipynb")


if __name__ == "__main__":
    main()
