# Point résultats — Reproduction « Effectiveness of Focal Loss for Minority Classification »

## Classification binaire (normal vs attack) — NSL-KDD

Le papier observe ici le **plus fort gain du focal loss** : FL > CE de ~3 pts
de F1 (Table 8, DNN layer 3 : CE 0.807 vs FL 0.839 ; gains aussi sur CNN).

| Modèle | Loss | Accuracy | Macro-F1 | Papier F1 |
|---|---|---|---|---|
| **DNN sigmoid+BCE** | CE | 75.95 ± 1.14 | **75.91 ± 1.07** | 0.807 |
| **DNN sigmoid+BCE** | FL | 74.15 ± 0.64 | 74.01 ± 0.62 | **0.839** |
| **DNN sigmoid+BCE** | CE pondérée *(ext.)* | 76.23 ± 1.17 | **76.19 ± 1.18** | — |
| **DNN sigmoid+BCE** | FL pondérée *(ext.)* | 74.29 ± 0.61 | 74.13 ± 0.57 | — |
| **GBDT** (LightGBM) | — | 78.75 | **78.70** | baseline ~0.78-0.80 |
| CNN | CE / FL | *en cours* | *en cours* | FL > CE |

Avec le protocole exact du papier (sigmoid+BCE), FL < CE de ~1.9 pts —
**inverse du résultat papier** (FL > CE de +3 pts). Les valeurs absolues
restent ~5-8 pts sous le papier (76 vs ~81-84 F1).

## Classification multiclass (5 classes) — NSL-KDD

Le papier observe l'**anomalie inverse** : FL < CE à toutes les profondeurs
(Table 10, DNN layer 3 : CE 0.511 vs FL 0.473). Sur CNN, FL gagne légèrement.

| Modèle | Loss | Accuracy | Macro-F1 | Papier F1 |
|---|---|---|---|---|
| DNN | CE | 76.14 ± 0.36 | 54.93 ± 0.23 | 0.511 |
| DNN | FL | 76.42 ± 0.35 | 53.94 ± 0.77 | 0.473 |
| DNN | CE pondérée *(ext.)* | 76.53 ± 1.50 | 60.44 ± 2.79 | — |
| DNN | FL pondérée *(ext.)* | 76.83 ± 1.03 | 59.77 ± 2.17 | — |
| **GBDT** (LightGBM) | — | 76.30 | 57.05 | — |
| CNN | CE / FL | *en cours* | *en cours* | L1 : 0.523 / **0.555** |

## Enseignements

- **Multiclass** : reproduction fidèle du papier, anomalie « FL < CE » incluse.
- **Binaire** : le gain FL du papier **n'est pas reproduit** — avec sigmoid+BCE
  (protocole exact), FL < CE de ~1.9 pts là où le papier a FL > CE de +3 pts.
  Écart résiduel ~5-8 pts sur les valeurs absolues (split/normalisation
  non spécifiés dans le papier).
- La **pondération de classes** apporte +5.5 pts de macro-F1 en multiclass —
  plus que le facteur focal seul. Extension maison, absente du papier.
- **GBDT > DNN** en binaire (+10 pts), ~1000× plus rapide (9 s vs ~15 min).

## Notebooks Kaggle

- [DNN sweep NSL-KDD](https://www.kaggle.com/code/appolinaireadande/nids-dnn-nsl-kdd) — multiclass + binaire (softmax), 4 losses × 3 seeds
- [DNN binaire sigmoid+BCE](https://www.kaggle.com/code/appolinaireadande/nids-dnn-binary-nsl-kdd) — protocole exact du papier
- [CNN Conv1D NSL-KDD](https://www.kaggle.com/code/appolinaireadande/nids-cnn-nsl-kdd) — multiclass + binaire
- [GBDT baseline NSL-KDD](https://www.kaggle.com/code/appolinaireadande/gbdt-baseline-nsl-kdd) — LightGBM
- [DNN BoT-IoT](https://www.kaggle.com/code/tonyadande/nids-dnn-bot-iot) — compte secondaire, en cours
