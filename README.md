# FL-NIDS, groupe 40

Projet scientifique S7 (École Centrale Casablanca, 2026-2027), encadrant M. Jebrane.
Article de départ : Mulyanto et al., *Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems*, Symmetry, 2021.

Dépôt d'expériences du groupe. Pour l'instant, il contient les tests classiques de Daniel (LinearSVC et naïve Bayes). Les autres parts (régression logistique, arbres, gradient boosting, puis réseaux de neurones) pourront y être regroupées.

## Contenu

| Chemin | Rôle |
|---|---|
| `PLAN-tests-classiques.md` | Plan, grille et choix de protocole des tests classiques |
| `notebooks/tests_classiques.py` | Source unique du notebook (cellules séparées par `# %%`) |
| `outils/construire_notebooks.py` | Fabrique un notebook Kaggle par jeu de données dans `kaggle/` |
| `kaggle/<jeu>/` | Notebook et `kernel-metadata.json` prêts à pousser sur Kaggle |
| `resultats/<jeu>/` | Résultats rapatriés de Kaggle (CSV, JSON) |

## Relancer

```bash
python outils/construire_notebooks.py <nom_utilisateur_kaggle>
kaggle kernels push -p kaggle/nslkdd
kaggle kernels status <nom_utilisateur_kaggle>/tests-classiques-nslkdd
kaggle kernels output <nom_utilisateur_kaggle>/tests-classiques-nslkdd -p resultats/nslkdd
```

En local, le notebook lit ses données dans `RACINE_DONNEES` et écrit dans `RACINE_SORTIE` (par défaut, les dossiers de Kaggle).
