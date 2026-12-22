# Profondeur et architecture : résultats agrégés

Source : `notebooks/architectures.py`. Valeurs en %, moyenne ± écart type sur 3 graines.
« Séparés » : toutes les graines d'une variante sont au-dessus (ou en dessous) de toutes celles de l'autre. Sinon, l'écart est dans le bruit des graines.

## NSL-KDD

### NSL-KDD, binaire

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 79.0 ± 0.7 | 79.9 ± 0.6 | 80.0 ± 1.3 | 79.0 ± 0.6 |
| dnn2 | 79.1 ± 0.8 | 79.1 ± 1.0 | 79.1 ± 2.3 | 79.2 ± 0.8 |
| dnn3 | 78.9 ± 0.8 | 78.5 ± 1.0 | 77.4 ± 1.9 | 79.0 ± 0.8 |
| cnn1 | 78.2 ± 1.3 | 78.2 ± 0.9 | 78.6 ± 1.3 | 78.2 ± 1.3 |
| cnn2 | 77.9 ± 1.2 | 77.4 ± 1.8 | 78.6 ± 1.7 | 78.1 ± 1.2 |
| cnn3 | 77.8 ± 0.6 | 78.1 ± 0.3 | 78.0 ± 0.9 | 77.9 ± 0.7 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | +1.0 | non | +1.0 | non | 79.0 / 80.0 | 81.1 / 81.4 | +0.3 | 1.3 |
| dnn2 | +0.1 | non | +0.1 | non | 79.1 / 79.2 | 80.6 / 82.5 | +1.9 | 1.5 |
| dnn3 | -0.4 | non | -0.4 | non | 78.9 / 78.5 | 80.7 / 84.0 | +3.2 | 1.4 |
| cnn1 | -0.0 | non | -0.0 | non | 78.2 / 78.2 | 83.4 / 83.3 | -0.0 | 2.6 |
| cnn2 | -0.5 | non | -0.5 | non | 77.9 / 77.5 | 83.7 / 85.1 | +1.4 | 2.4 |
| cnn3 | +0.3 | non | +0.3 | non | 77.8 / 78.1 | 83.7 / 84.9 | +1.2 | 1.2 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 80.8 / 81.7 / 80.7 | 6.5 / 5.9 / 6.8 | -0.9 | non |
| dnn2 | 80.9 / 81.1 / 81.0 | 6.0 / 4.8 / 6.0 | +0.0 | non |
| dnn3 | 81.0 / 79.7 / 81.1 | 3.9 / 4.1 / 4.0 | +1.5 | non |
| cnn1 | 80.1 / 80.5 / 80.1 | 6.0 / 5.7 / 6.0 | -0.4 | non |
| cnn2 | 79.7 / 80.3 / 79.9 | 7.4 / 7.5 / 7.4 | -0.4 | non |
| cnn3 | 79.6 / 80.0 / 79.7 | 7.2 / 5.7 / 7.2 | -0.1 | non |

### NSL-KDD, multiclasse

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 60.8 ± 1.1 | 60.1 ± 1.7 | 58.0 ± 0.5 | 56.7 ± 0.9 |
| dnn2 | 60.9 ± 2.1 | 59.5 ± 1.1 | 58.9 ± 1.7 | 56.5 ± 2.8 |
| dnn3 | 60.3 ± 1.2 | 59.9 ± 2.4 | 57.8 ± 2.5 | 56.2 ± 0.6 |
| cnn1 | 59.0 ± 2.7 | 60.9 ± 2.6 | 60.7 ± 3.7 | 57.6 ± 5.6 |
| cnn2 | 57.2 ± 2.0 | 59.0 ± 1.9 | 61.5 ± 2.0 | 58.2 ± 3.0 |
| cnn3 | 56.0 ± 1.1 | 57.4 ± 1.7 | 55.9 ± 2.5 | 56.3 ± 1.8 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | -0.7 | non | +0.0 | non | 77.3 / 77.3 | 74.7 / 74.6 | -0.1 | 1.7 |
| dnn2 | -1.4 | non | -0.7 | non | 78.2 / 77.5 | 74.8 / 75.3 | +0.4 | 1.3 |
| dnn3 | -0.4 | non | -0.0 | non | 78.0 / 77.9 | 76.7 / 75.1 | -1.6 | 1.1 |
| cnn1 | +1.9 | non | +0.9 | non | 77.0 / 77.9 | 76.5 / 77.4 | +0.9 | 1.3 |
| cnn2 | +1.8 | non | +0.2 | non | 75.8 / 76.0 | 78.4 / 78.3 | -0.1 | 2.0 |
| cnn3 | +1.4 | non | -0.4 | non | 75.1 / 74.7 | 76.1 / 75.3 | -0.8 | 1.5 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 57.7 / 64.3 / 68.1 | 4.9 / 3.9 / 8.2 | -1.4 | oui, en dessous |
| dnn2 | 57.7 / 62.6 / 67.3 | 2.8 / 3.1 / 5.6 | -2.5 | non |
| dnn3 | 57.1 / 63.3 / 65.2 | 4.0 / 3.3 / 5.8 | -1.6 | non |
| cnn1 | 55.8 / 63.1 / 65.3 | 6.8 / 7.7 / 8.2 | -3.1 | non |
| cnn2 | 55.0 / 59.9 / 64.0 | 7.3 / 6.0 / 7.7 | -3.2 | non |
| cnn3 | 53.3 / 60.0 / 64.3 | 7.1 / 8.1 / 8.1 | +0.4 | non |

## Synthèse sur toutes les cases

- Cases comparées : 12.
- La Focal Loss est séparée au-dessus de la CE (F1 macro) dans 0 cases, en dessous dans 0, dans le bruit dans 12.

Écart moyen focale − ce (F1 macro, points) selon la profondeur, toutes cases confondues :

- profondeur 1 : +0.54
- profondeur 2 : -0.01
- profondeur 3 : +0.26

## Contrôle : dnn3 contre l'expérience du 18/12 (même réseau, mêmes graines)

| Jeu | Tâche | Variante | F1 macro 18/12 | F1 macro ici |
|---|---|---|---|---|
| NSL-KDD | binaire | ce | 78.9 | 78.9 |
| NSL-KDD | binaire | focale | 78.5 | 78.5 |
| NSL-KDD | binaire | ce_ponderee | 77.4 | 77.4 |
| NSL-KDD | multiclasse | ce | 60.3 | 60.3 |
| NSL-KDD | multiclasse | focale | 59.9 | 59.9 |
| NSL-KDD | multiclasse | ce_ponderee | 57.8 | 57.8 |
