# Modèles classiques et grille DNN / CNN (Daniel)

Partie de Daniel dans le projet FL-NIDS du groupe 40 (voir le [README](../../README.md) et la [synthèse](../../SYNTHESE-EQUIPE.md) à la racine).
Code en PyTorch et scikit-learn, exécuté sur Kaggle. Les trois jeux : NSL-KDD, UNSW-NB15, Bot-IoT (version 5 %).

## Les trois études, dans l'ordre

| Étude | Question | Rapport | Tableaux |
|---|---|---|---|
| Tests classiques (18/12) | LinearSVC et naïve Bayes : standard, pondéré, SMOTE | [`RAPPORT-tests-classiques.md`](RAPPORT-tests-classiques.md) | `resultats/TABLEAUX.md` |
| Compléments (18-19/12) | Réseau dnn3 : CE, CE pondérée, Focal Loss ; réglage de C pour LinearSVC | [`RAPPORT-complements.md`](RAPPORT-complements.md) | `resultats/COMPLEMENTS.md` |
| Architectures (21-22/12) | Grille de l'article (DNN et CNN à 1, 2, 3 couches) × CE, Focal Loss, CE pondérée, correction après coup × 3 graines ; attaques vues / jamais vues | [`RAPPORT-architectures.md`](RAPPORT-architectures.md) | `resultats/ARCHITECTURES.md` |

## Contenu

| Chemin | Rôle |
|---|---|
| `PLAN-tests-classiques.md` | Plan, grille et choix de protocole des tests classiques |
| `notebooks/commun.py` | Chargement et prétraitement communs aux trois jeux |
| `notebooks/tests_classiques.py`, `reseau.py`, `architectures.py` | Sources des notebooks (cellules séparées par `# %%`) |
| `outils/construire_notebooks.py` | Fabrique les notebooks Kaggle dans `kaggle/` |
| `kaggle/<jeu>-<étude>/` | Notebook et `kernel-metadata.json` prêts à pousser sur Kaggle |
| `resultats/<étude>/<jeu>/` | Résultats rapatriés de Kaggle (CSV, JSON, journaux) |
| `outils/agreger*.py` | Produisent les tableaux `resultats/*.md` |
| `outils/verifier_priors_nb.py` | Vérifie pourquoi la pondération change peu le naïve Bayes |

## Relancer

```bash
python outils/construire_notebooks.py <nom_utilisateur_kaggle>
kaggle kernels push -p kaggle/nslkdd
kaggle kernels status <nom_utilisateur_kaggle>/tests-classiques-nsl-kdd
kaggle kernels output <nom_utilisateur_kaggle>/tests-classiques-nsl-kdd -p .
python outils/agreger.py
```

Noms des notebooks sur Kaggle : `tests-classiques-nsl-kdd`, `tests-classiques-unsw-nb15`, `tests-classiques-bot-iot`.
`kernels output` dépose les résultats dans `resultats/<jeu>/` et le journal d'exécution à la racine (à renommer en `resultats/<jeu>/kaggle.log`).

En local, le notebook lit ses données dans `RACINE_DONNEES` et écrit dans `RACINE_SORTIE` (par défaut, les dossiers de Kaggle).
