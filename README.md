# FL-NIDS : reproduction et critique de la Focal Loss en détection d'intrusions

Projet scientifique S7, groupe 40 (École Centrale Casablanca, 2026-2027).
Article de départ : Mulyanto et al., *Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems*, Symmetry 2021 ([`article/`](article/)).

Ce dépôt réunit les travaux de tout le groupe. **Commencer par [`SYNTHESE-EQUIPE.md`](SYNTHESE-EQUIPE.md)** : qui a fait quoi, les résultats côte à côte, ce qui concorde, ce qui se contredit, ce qui reste à faire.

## Organisation

```
nn-research-papers/
├── README.md            → ce fichier
├── SYNTHESE-EQUIPE.md   → nos résultats côte à côte, mis à jour au fil de l'eau
├── commun/              → ce qu'on décide ensemble
│   └── protocole.md     → prétraitement, validation, métriques, graines (à fixer ensemble)
├── article/             → les deux articles : Mulyanto et al. (2021), Menon et al. (2021)
└── travaux/             → le travail de chacun, autonome (code + résultats)
    ├── appolinaire/     → réseaux codés à la main (DNN, CNN), GBDT, recherche bibliographique
    ├── mame-lesse/      → arbres de décision
    └── daniel/          → modèles classiques, grille DNN / CNN de l'article
```

| Dossier | Auteur | Point d'entrée |
|---|---|---|
| [`travaux/appolinaire/`](travaux/appolinaire/) | Appolinaire | [`RESULTS.md`](travaux/appolinaire/RESULTS.md), [`research/README.md`](travaux/appolinaire/research/README.md), [`STRUCTURE.md`](travaux/appolinaire/STRUCTURE.md) |
| [`travaux/mame-lesse/`](travaux/mame-lesse/) | Mame Lesse | [`README.md`](travaux/mame-lesse/README.md) |
| [`travaux/daniel/`](travaux/daniel/) | Daniel | [`README.md`](travaux/daniel/README.md) |

## Règles de fonctionnement

1. **Chacun garde son dossier dans `travaux/`**, avec son code et ses résultats. On ne modifie pas le dossier des autres.
2. **Ce qu'on décide ensemble va dans `commun/`** : d'abord le protocole, puis peut-être un chargement des données unique.
3. **L'assemblage par thème se fait dans la synthèse et dans le rapport final**, pas en réorganisant le code.

Chaque dossier de `travaux/` se lance depuis lui-même : `cd travaux/<nom>`, puis les commandes de son README (par exemple `pip install -r requirements.txt`, `python -m pytest`).

## Historique

La centralisation date du 22/12/2026.
- Les travaux de Mame Lesse et de Daniel ont été importés avec leur historique Git complet (`git subtree`) : chaque commit garde son auteur. Les dépôts d'origine restent en place ([`classicalman33-rgb/nids-decision-trees`](https://github.com/classicalman33-rgb/nids-decision-trees) et le dépôt privé de Daniel).
- Le travail d'Appolinaire a été déplacé de la racine vers `travaux/appolinaire/` avec `git mv`. `git log --follow <fichier>` retrouve l'historique d'un fichier d'avant le déplacement.
- Les tests ont été relancés après le déplacement : Appolinaire 101 réussis et 6 échecs, exactement comme avant le déplacement (`tests/test_single_neuron_training.py` et `tests/test_training_diagnostics.py`) ; Mame Lesse 6 sur 6 ; les tableaux de Daniel se régénèrent à l'identique.
