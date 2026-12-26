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

## UNSW-NB15

### UNSW-NB15, binaire

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 85.8 ± 1.1 | 87.3 ± 1.2 | 87.6 ± 0.9 | 89.2 ± 1.0 |
| dnn2 | 86.1 ± 0.3 | 88.8 ± 1.0 | 86.6 ± 0.6 | 89.3 ± 0.3 |
| dnn3 | 85.8 ± 0.3 | 89.5 ± 1.0 | 87.4 ± 0.7 | 88.9 ± 0.7 |
| cnn1 | 85.2 ± 1.5 | 83.1 ± 7.6 | 86.8 ± 0.5 | 89.7 ± 1.2 |
| cnn2 | 86.8 ± 0.6 | 91.2 ± 0.3 | 89.5 ± 0.6 | 90.7 ± 0.4 |
| cnn3 | 86.9 ± 0.1 | 91.0 ± 0.2 | 89.0 ± 0.4 | 90.3 ± 0.5 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | +1.5 | non | +1.2 | non | 86.4 / 87.6 | 85.5 / 85.9 | +0.4 | 1.9 |
| dnn2 | +2.7 | oui, au-dessus | +2.4 | oui, au-dessus | 86.6 / 89.0 | 85.8 / 86.6 | +0.8 | 0.4 |
| dnn3 | +3.7 | oui, au-dessus | +3.3 | oui, au-dessus | 86.4 / 89.7 | 86.1 / 86.0 | -0.0 | 0.5 |
| cnn1 | -2.1 | non | -1.6 | non | 86.0 / 84.3 | 86.7 / 87.8 | +1.1 | 2.6 |
| cnn2 | +4.4 | oui, au-dessus | +4.0 | oui, au-dessus | 87.3 / 91.4 | 85.7 / 87.7 | +2.0 | 1.1 |
| cnn3 | +4.1 | oui, au-dessus | +3.8 | oui, au-dessus | 87.4 / 91.2 | 87.0 / 86.7 | -0.2 | 0.2 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 85.1 / 87.2 / 88.8 | 27.2 / 21.0 / 16.6 | +1.5 | non |
| dnn2 | 85.4 / 86.0 / 88.9 | 26.4 / 24.1 / 17.0 | +2.7 | oui, au-dessus |
| dnn3 | 85.1 / 86.9 / 88.5 | 27.1 / 22.1 / 17.8 | +1.5 | oui, au-dessus |
| cnn1 | 84.5 / 86.2 / 89.3 | 29.4 / 25.6 / 15.7 | +2.9 | oui, au-dessus |
| cnn2 | 86.1 / 89.0 / 90.3 | 25.9 / 19.1 / 15.3 | +1.1 | oui, au-dessus |
| cnn3 | 86.2 / 88.5 / 89.9 | 25.4 / 20.9 / 16.2 | +1.3 | oui, au-dessus |

### UNSW-NB15, multiclasse

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 44.2 ± 0.6 | 44.2 ± 0.9 | 41.7 ± 0.5 | 40.0 ± 0.3 |
| dnn2 | 45.9 ± 1.1 | 45.6 ± 1.2 | 42.6 ± 0.9 | 40.8 ± 1.1 |
| dnn3 | 45.8 ± 0.8 | 45.5 ± 1.6 | 42.3 ± 0.6 | 41.2 ± 1.0 |
| cnn1 | 41.8 ± 2.1 | 41.7 ± 0.8 | 42.0 ± 0.5 | 39.3 ± 1.2 |
| cnn2 | 45.3 ± 1.3 | 44.6 ± 0.4 | 41.6 ± 0.5 | 42.6 ± 0.6 |
| cnn3 | 44.9 ± 0.4 | 43.6 ± 0.2 | 41.8 ± 0.5 | 41.7 ± 0.3 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | +0.1 | non | -0.2 | non | 73.6 / 73.4 | 72.9 / 72.3 | -0.6 | 2.3 |
| dnn2 | -0.3 | non | +0.5 | non | 76.2 / 76.6 | 75.6 / 74.4 | -1.3 | 1.3 |
| dnn3 | -0.3 | non | -1.5 | non | 76.3 / 74.8 | 75.2 / 73.4 | -1.8 | 2.0 |
| cnn1 | -0.1 | non | -1.8 | non | 74.9 / 73.1 | 72.9 / 72.3 | -0.6 | 5.6 |
| cnn2 | -0.7 | non | -0.8 | non | 75.3 / 74.6 | 75.6 / 74.4 | -1.3 | 2.2 |
| cnn3 | -1.3 | oui, en dessous | +0.2 | non | 75.6 / 75.8 | 75.2 / 73.4 | -1.8 | 1.2 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 47.4 / 60.4 / 60.9 | 30.1 / 41.0 / 42.0 | -1.7 | oui, en dessous |
| dnn2 | 48.0 / 61.3 / 62.0 | 23.6 / 40.9 / 40.7 | -1.8 | oui, en dessous |
| dnn3 | 48.1 / 61.6 / 62.0 | 23.3 / 41.2 / 40.4 | -1.1 | non |
| cnn1 | 44.6 / 59.2 / 59.1 | 27.7 / 42.1 / 41.9 | -2.7 | oui, en dessous |
| cnn2 | 48.9 / 59.5 / 62.5 | 25.4 / 41.8 / 40.1 | +1.0 | oui, au-dessus |
| cnn3 | 48.4 / 60.3 / 62.1 | 25.0 / 42.0 / 40.3 | -0.1 | non |

## Bot-IoT

### Bot-IoT, binaire

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 93.8 ± 1.1 | 94.0 ± 0.5 | 79.6 ± 6.5 | 55.1 ± 2.7 |
| dnn2 | 94.4 ± 1.0 | 94.6 ± 0.8 | 80.9 ± 3.0 | 66.7 ± 13.6 |
| dnn3 | 93.9 ± 0.5 | 93.4 ± 1.3 | 75.9 ± 2.1 | 54.8 ± 3.1 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | +0.2 | non | -0.0 | non | 100.0 / 100.0 | 89.3 / 84.5 | -4.8 | 0.0 |
| dnn2 | +0.3 | non | +0.0 | non | 100.0 / 100.0 | 78.1 / 79.5 | +1.4 | 0.0 |
| dnn3 | -0.5 | non | -0.0 | non | 100.0 / 100.0 | 78.4 / 75.3 | -3.1 | 0.0 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 92.8 / 100.0 / 99.9 | 14.4 / 0.0 / 0.0 | -24.5 | oui, en dessous |
| dnn2 | 96.1 / 100.0 / 100.0 | 7.7 / 0.0 / 0.0 | -14.3 | non |
| dnn3 | 96.1 / 99.5 / 99.8 | 7.7 / 1.1 / 0.0 | -21.0 | oui, en dessous |

### Bot-IoT, multiclasse

**F1 macro**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn1 | 91.5 ± 0.7 | 90.9 ± 0.5 | 76.5 ± 3.8 | 61.0 ± 1.7 |
| dnn2 | 93.2 ± 0.1 | 92.5 ± 1.1 | 73.9 ± 3.5 | 64.4 ± 1.3 |
| dnn3 | 92.8 ± 1.3 | 91.9 ± 1.2 | 77.0 ± 1.9 | 69.3 ± 4.0 |

**Effet de γ (focale − ce) et comparaison avec l'article**

| Réseau | Écart F1 macro | Séparés ? | Écart exactitude | Séparés ? | Exactitude ce / focale (nous) | Exactitude ce / focale (article) | Écart article | Étendue des graines ce (exactitude) |
|---|---|---|---|---|---|---|---|---|
| dnn1 | -0.6 | non | -0.2 | non | 97.2 / 96.9 | 98.2 / 98.6 | +0.4 | 0.2 |
| dnn2 | -0.7 | non | -0.1 | non | 97.7 / 97.5 | 99.7 / 99.7 | +0.0 | 0.1 |
| dnn3 | -0.9 | non | +0.1 | non | 97.4 / 97.5 | 99.8 / 99.8 | +0.0 | 0.8 |

**Rééquilibrer pendant l'entraînement ou corriger après coup**

| Réseau | Rappel macro ce / pondérée / ajustée | Fausses alertes ce / pondérée / ajustée | F1 macro ajustée − pondérée | Séparés ? |
|---|---|---|---|---|
| dnn1 | 89.2 / 96.4 / 95.2 | 15.4 / 0.4 / 3.2 | -15.5 | oui, en dessous |
| dnn2 | 92.2 / 94.8 / 95.9 | 8.8 / 0.4 / 1.8 | -9.5 | oui, en dessous |
| dnn3 | 90.7 / 96.7 / 96.4 | 10.5 / 1.4 / 4.2 | -7.7 | oui, en dessous |

## Synthèse sur toutes les cases

- Cases comparées : 30.
- La Focal Loss est séparée au-dessus de la CE (F1 macro) dans 4 cases, en dessous dans 1, dans le bruit dans 25.

Écart moyen focale − ce (F1 macro, points) selon la profondeur, toutes cases confondues :

- profondeur 1 : +0.12
- profondeur 2 : +0.56
- profondeur 3 : +0.59

## Contrôle : dnn3 contre l'expérience du 18/12 (même réseau, mêmes graines)

| Jeu | Tâche | Variante | F1 macro 18/12 | F1 macro ici |
|---|---|---|---|---|
| NSL-KDD | binaire | ce | 78.9 | 78.9 |
| NSL-KDD | binaire | focale | 78.5 | 78.5 |
| NSL-KDD | binaire | ce_ponderee | 77.4 | 77.4 |
| NSL-KDD | multiclasse | ce | 60.3 | 60.3 |
| NSL-KDD | multiclasse | focale | 59.9 | 59.9 |
| NSL-KDD | multiclasse | ce_ponderee | 57.8 | 57.8 |
| UNSW-NB15 | binaire | ce | 85.8 | 85.8 |
| UNSW-NB15 | binaire | focale | 89.5 | 89.5 |
| UNSW-NB15 | binaire | ce_ponderee | 87.4 | 87.4 |
| UNSW-NB15 | multiclasse | ce | 45.8 | 45.8 |
| UNSW-NB15 | multiclasse | focale | 45.5 | 45.5 |
| UNSW-NB15 | multiclasse | ce_ponderee | 42.3 | 42.3 |
| Bot-IoT | binaire | ce | 93.9 | 93.9 |
| Bot-IoT | binaire | focale | 93.4 | 93.4 |
| Bot-IoT | binaire | ce_ponderee | 75.9 | 75.9 |
| Bot-IoT | multiclasse | ce | 92.8 | 92.8 |
| Bot-IoT | multiclasse | focale | 91.9 | 91.9 |
| Bot-IoT | multiclasse | ce_ponderee | 77.0 | 77.0 |
