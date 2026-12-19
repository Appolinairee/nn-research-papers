# Compléments : réglage de C et réseau de neurones

Valeurs en pourcentage. Produit par `outils/agreger_complements.py`.

## 1. Réglage de C (LinearSVC)

C choisi sur la validation (meilleur F1 macro), puis mesure unique sur le test. « C = 1 » reprend la grille par défaut. SMOTE : moyenne de 3 graines.

### NSL-KDD

F1 macro de validation selon C :

| tâche | variante | C = 0.001 | C = 0.01 | C = 0.1 | C = 1 | C = 10 |
|---|---|---|---|---|---|---|
| binaire | standard | 97.0 | 97.2 | 97.3 | 97.3 | 97.4 |
| binaire | ponderation | 97.1 | 97.2 | 97.3 | 97.4 | 97.4 |
| binaire | smote | 97.1 | 97.2 | 97.3 | 97.4 | 97.4 |
| multiclasse | standard | 59.7 | 72.0 | 86.2 | 87.5 | 87.8 |
| multiclasse | ponderation | 74.1 | 75.3 | 75.9 | 76.2 | 76.3 ⚠ |
| multiclasse | smote | 64.7 | 65.9 | 66.9 | 67.7 | 68.3 |

⚠ : non convergé (5 000 itérations).

Sur le test :

| tâche | variante | C retenu | F1 macro (C = 1) | F1 macro (C retenu) | écart | fausses alertes (C = 1) | fausses alertes (C retenu) |
|---|---|---|---|---|---|---|---|
| binaire | standard | 10 | 75.1 | 75.1 | +0.0 | 7.5 | 7.5 |
| binaire | ponderation | 10 | 75.3 | 75.3 | +0.0 | 7.6 | 7.6 |
| binaire | smote | 10 | 75.2 | 75.2 | +0.0 | 7.6 | 7.5 |
| multiclasse | standard | 10 | 55.4 | 55.5 | +0.1 | 7.2 | 7.2 |
| multiclasse | ponderation | 10 | 53.2 | 52.6 | -0.6 | 7.7 | 7.7 |
| multiclasse | smote | 10 | 59.7 | 59.7 | -0.0 | 9.3 | 9.2 |

### UNSW-NB15

F1 macro de validation selon C :

| tâche | variante | C = 0.001 | C = 0.01 | C = 0.1 | C = 1 | C = 10 |
|---|---|---|---|---|---|---|
| binaire | standard | 92.2 | 92.2 | 92.3 | 92.4 | 92.4 |
| binaire | ponderation | 92.0 | 92.1 | 92.2 | 92.3 | 92.3 |
| binaire | smote | 92.0 | 92.1 | 92.3 | 92.3 | 92.3 |
| multiclasse | standard | 38.5 | 39.3 | 39.9 | 40.1 | 40.2 |
| multiclasse | ponderation | 44.0 | 44.5 | 45.3 | 45.6 | 45.6 ⚠ |
| multiclasse | smote | 37.2 | 37.5 | 38.2 | 40.1 | 40.3 |

⚠ : non convergé (5 000 itérations).

Sur le test :

| tâche | variante | C retenu | F1 macro (C = 1) | F1 macro (C retenu) | écart | fausses alertes (C = 1) | fausses alertes (C retenu) |
|---|---|---|---|---|---|---|---|
| binaire | standard | 10 | 79.7 | 79.8 | +0.1 | 40.0 | 39.9 |
| binaire | ponderation | 10 | 82.3 | 82.3 | +0.0 | 29.7 | 29.7 |
| binaire | smote | 1 | 82.5 | 82.5 | +0.0 | 29.4 | 29.4 |
| multiclasse | standard | 10 | 33.6 | 33.6 | +0.1 | 38.2 | 38.1 |
| multiclasse | ponderation | 1 | 40.0 | 40.0 | +0.0 | 42.0 | 42.0 |
| multiclasse | smote | 10 | 35.6 | 35.7 | +0.1 | 42.4 | 42.4 |

### Bot-IoT

F1 macro de validation selon C :

| tâche | variante | C = 0.001 | C = 0.01 | C = 0.1 | C = 1 | C = 10 |
|---|---|---|---|---|---|---|
| binaire | standard | 52.6 | 68.1 | 79.8 | 83.8 | 83.3 |
| binaire | ponderation | 52.9 | 53.0 ⚠ | 56.0 | 56.5 | 55.5 ⚠ |
| binaire | smote | 53.8 | 55.8 | 57.0 | 57.2 | 57.2 |
| multiclasse | standard | 44.8 | 48.7 | 49.3 | 50.5 | 50.5 |
| multiclasse | ponderation | 52.2 | 52.5 | 52.4 | 50.8 | 50.5 |
| multiclasse | smote | 45.2 | 46.6 | 47.5 | 48.4 | 48.5 |

⚠ : non convergé (5 000 itérations).

Sur le test :

| tâche | variante | C retenu | F1 macro (C = 1) | F1 macro (C retenu) | écart | fausses alertes (C = 1) | fausses alertes (C retenu) |
|---|---|---|---|---|---|---|---|
| binaire | standard | 1 | 86.7 | 86.7 | +0.0 | 31.6 | 31.6 |
| binaire | ponderation | 1 | 53.4 | 53.4 | +0.0 | 0.0 | 0.0 |
| binaire | smote | 1 | 57.3 | 57.3 | +0.0 | 0.7 | 0.7 |
| multiclasse | standard | 1 | 49.8 | 49.8 | +0.0 | 97.9 | 97.9 |
| multiclasse | ponderation | 0.01 | 50.2 | 51.2 | +0.9 | 93.7 | 89.5 |
| multiclasse | smote | 10 | 48.0 | 48.3 | +0.2 | 3.2 | 3.2 |

## 2. Réseau de neurones : plan 2 × 2

Moyenne ± écart type sur 3 graines. `ce` : γ = 0, poids de l'article ; `ce_ponderee` : γ = 0, classes rééquilibrées ; `focale` : γ = 2, α = 0,25 comme l'article ; `focale_ponderee` : γ = 2, classes rééquilibrées.

### NSL-KDD

| tâche | fonction de coût | F1 macro | rappel macro | fausses alertes | détection | epoch retenue |
|---|---|---|---|---|---|---|
| binaire | ce | 78.9 ± 0.8 | 81.0 | 3.9 | 66.0 | 19 |
| binaire | ce_ponderee | 77.4 ± 1.9 | 79.7 | 4.1 | 63.6 | 19 |
| binaire | focale | 78.5 ± 1.0 | 80.6 | 4.9 | 66.1 | 24 |
| binaire | focale_ponderee | 77.8 ± 0.8 | 80.3 | 2.7 | 63.3 | 24 |
| binaire | *LinearSVC ponderation (repère)* | 75.3 | 77.4 | 7.6 | 62.4 |  |
| multiclasse | ce | 60.3 ± 1.2 | 57.1 | 4.0 | 66.7 | 13 |
| multiclasse | ce_ponderee | 57.8 ± 2.5 | 63.3 | 3.3 | 69.6 | 16 |
| multiclasse | focale | 59.9 ± 2.4 | 56.7 | 2.8 | 65.7 | 12 |
| multiclasse | focale_ponderee | 58.9 ± 3.9 | 61.8 | 3.1 | 68.1 | 14 |
| multiclasse | *LinearSVC smote (repère)* | 59.7 | 65.6 | 9.3 | 76.6 |  |

Effets séparés sur le F1 macro (en points) :

| tâche | γ sans rééquilibrage (focale − ce) | γ avec rééquilibrage (focale_ponderee − ce_ponderee) | rééquilibrage avec γ = 0 (ce_ponderee − ce) | rééquilibrage avec γ = 2 (focale_ponderee − focale) |
|---|---|---|---|---|
| binaire | -0.4 | +0.4 | -1.5 | -0.7 |
| multiclasse | -0.4 | +1.1 | -2.5 | -1.0 |

Rappel par classe, multiclasse :

| fonction de coût | DoS | Probe | R2L | U2R | normal |
|---|---|---|---|---|---|
| ce | 84.7 | 68.9 | 8.7 | 27.4 | 96.0 |
| ce_ponderee | 81.3 | 71.2 | 15.4 | 51.7 | 96.7 |
| focale | 83.0 | 68.7 | 9.0 | 25.4 | 97.2 |
| focale_ponderee | 80.5 | 69.9 | 14.6 | 47.3 | 96.9 |

### UNSW-NB15

| tâche | fonction de coût | F1 macro | rappel macro | fausses alertes | détection | epoch retenue |
|---|---|---|---|---|---|---|
| binaire | ce | 85.8 ± 0.3 | 85.1 | 27.1 | 97.4 | 35 |
| binaire | ce_ponderee | 87.4 ± 0.7 | 86.9 | 22.1 | 95.9 | 18 |
| binaire | focale | 89.5 ± 1.0 | 89.2 | 15.8 | 94.2 | 19 |
| binaire | focale_ponderee | 87.9 ± 1.2 | 87.4 | 20.8 | 95.6 | 23 |
| binaire | *LinearSVC smote (repère)* | 82.5 | 82.1 | 29.4 | 93.5 |  |
| multiclasse | ce | 45.8 ± 0.8 | 48.1 | 23.3 | 96.3 | 43 |
| multiclasse | ce_ponderee | 42.3 ± 0.6 | 61.6 | 41.2 | 99.8 | 20 |
| multiclasse | focale | 45.5 ± 1.6 | 48.8 | 26.1 | 96.8 | 31 |
| multiclasse | focale_ponderee | 42.7 ± 0.9 | 61.5 | 41.2 | 99.8 | 20 |
| multiclasse | *LinearSVC ponderation (repère)* | 40.0 | 58.7 | 42.0 | 99.6 |  |

Effets séparés sur le F1 macro (en points) :

| tâche | γ sans rééquilibrage (focale − ce) | γ avec rééquilibrage (focale_ponderee − ce_ponderee) | rééquilibrage avec γ = 0 (ce_ponderee − ce) | rééquilibrage avec γ = 2 (focale_ponderee − focale) |
|---|---|---|---|---|
| binaire | +3.7 | +0.5 | +1.7 | -1.6 |
| multiclasse | -0.3 | +0.5 | -3.5 | -2.8 |

Rappel par classe, multiclasse :

| fonction de coût | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Normal | Reconnaissance | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|
| ce | 0.8 | 6.4 | 12.0 | 87.9 | 46.6 | 96.6 | 76.7 | 80.2 | 59.7 | 14.4 |
| ce_ponderee | 20.0 | 43.9 | 36.9 | 49.6 | 62.9 | 96.2 | 58.8 | 83.8 | 83.3 | 81.1 |
| focale | 0.9 | 10.9 | 11.4 | 84.3 | 50.9 | 96.5 | 73.9 | 80.7 | 58.9 | 19.7 |
| focale_ponderee | 19.2 | 40.8 | 40.5 | 50.1 | 64.5 | 96.1 | 58.8 | 84.4 | 79.2 | 81.1 |

### Bot-IoT

| tâche | fonction de coût | F1 macro | rappel macro | fausses alertes | détection | epoch retenue |
|---|---|---|---|---|---|---|
| binaire | ce | 93.9 ± 0.5 | 96.1 | 7.7 | 100.0 | 9 |
| binaire | ce_ponderee | 75.9 ± 2.1 | 99.5 | 1.1 | 100.0 | 13 |
| binaire | focale | 93.4 ± 1.3 | 96.0 | 8.1 | 100.0 | 13 |
| binaire | focale_ponderee | 70.9 ± 4.0 | 97.9 | 4.2 | 100.0 | 9 |
| binaire | *LinearSVC standard (repère)* | 86.7 | 84.2 | 31.6 | 100.0 |  |
| multiclasse | ce | 92.8 ± 1.3 | 90.7 | 10.5 | 100.0 | 25 |
| multiclasse | ce_ponderee | 77.0 ± 1.9 | 96.7 | 1.4 | 100.0 | 28 |
| multiclasse | focale | 91.9 ± 1.2 | 90.0 | 10.5 | 100.0 | 21 |
| multiclasse | focale_ponderee | 71.7 ± 4.7 | 95.2 | 0.0 | 100.0 | 19 |
| multiclasse | *LinearSVC ponderation (repère)* | 50.2 | 54.7 | 93.7 | 100.0 |  |

Effets séparés sur le F1 macro (en points) :

| tâche | γ sans rééquilibrage (focale − ce) | γ avec rééquilibrage (focale_ponderee − ce_ponderee) | rééquilibrage avec γ = 0 (ce_ponderee − ce) | rééquilibrage avec γ = 2 (focale_ponderee − focale) |
|---|---|---|---|---|
| binaire | -0.5 | -5.0 | -18.0 | -22.5 |
| multiclasse | -0.9 | -5.3 | -15.8 | -20.2 |

Rappel par classe, multiclasse :

| fonction de coût | DDoS | DoS | Normal | Reconnaissance | Theft |
|---|---|---|---|---|---|
| ce | 97.0 | 98.0 | 89.5 | 96.1 | 72.9 |
| ce_ponderee | 94.3 | 98.1 | 98.6 | 98.8 | 93.8 |
| focale | 96.6 | 98.7 | 89.5 | 96.8 | 68.8 |
| focale_ponderee | 94.4 | 97.3 | 100.0 | 98.8 | 85.4 |
