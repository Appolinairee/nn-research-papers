# FL-NIDS : reproduction et critique de la Focal Loss en détection d'intrusions

Projet scientifique S7, groupe 40 (École Centrale Casablanca, 2026-2027).
Article de départ : Mulyanto et al., *Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems*, Symmetry 2021 (`Effectiveness of Focal Loss for Minority Classification.pdf`).

Ce dépôt réunit les travaux de tout le groupe. **Commencer par [`SYNTHESE-EQUIPE.md`](SYNTHESE-EQUIPE.md)** : qui a fait quoi, les résultats côte à côte, ce qui concorde, ce qui se contredit, ce qui reste à faire.

## Où est quoi

| Travail | Auteur | Où | Point d'entrée |
|---|---|---|---|
| Réseaux codés à la main (DNN, CNN), Focal Loss, GBDT, recherche bibliographique | Appolinaire | racine : `src/`, `notebooks/`, `tests/`, `research/` | [`RESULTS.md`](RESULTS.md), [`research/README.md`](research/README.md) |
| Arbres de décision : pourquoi ils échouent sur NSL-KDD et UNSW-NB15 | Mame Lesse | [`travaux/arbres-de-decision/`](travaux/arbres-de-decision/) | son [`README.md`](travaux/arbres-de-decision/README.md) |
| Modèles classiques (LinearSVC, naïve Bayes), puis grille DNN / CNN de l'article sur les 3 jeux | Daniel | [`travaux/classiques-et-architectures/`](travaux/classiques-et-architectures/) | son [`README.md`](travaux/classiques-et-architectures/README.md) |

Le travail d'Appolinaire reste à la racine : ses notebooks importent `src/` depuis la racine du dépôt, et le déplacer les casserait.

Les deux autres travaux ont été importés avec leur historique Git complet (`git subtree`). Par exemple, `git log -- travaux/arbres-de-decision` montre les commits d'origine, chacun sous le nom de son auteur. Les dépôts d'origine restent en place : [`classicalman33-rgb/nids-decision-trees`](https://github.com/classicalman33-rgb/nids-decision-trees) et le dépôt privé de Daniel.

Chaque dossier de `travaux/` est autonome : ses dépendances, ses chemins relatifs, ses résultats. On le lance depuis son propre dossier.

## Travail d'Appolinaire (racine)

**Modèles implémentés**
- **DNN** : perceptron multicouche codé à la main (NumPy / CuPy), avec CE et Focal Loss.
- **CNN** : couches Conv1D et MaxPool1D codées à la main (`src/cnn/`).
- **GBDT** : LightGBM, la référence absente de l'article (`src/baselines/gbdt.py`).

Organisation du code : [`STRUCTURE.md`](STRUCTURE.md). Reste à faire : [`TODO.md`](TODO.md). Réorganisation de novembre : [`MIGRATION.md`](MIGRATION.md).

**Installation**

```bash
pip install -r requirements.txt
```
