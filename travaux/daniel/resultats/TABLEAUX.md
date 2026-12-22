# Tableaux communs, tests classiques

Valeurs en pourcentage. SMOTE : moyenne de 3 graines (plus grand écart type observé entre graines, toutes mesures confondues : 0.78 point).

### Mesures globales, binaire

| jeu | modele | variante | accuracy | precision_macro | rappel_macro | f1_macro | taux_fausses_alertes | taux_detection |
|---|---|---|---|---|---|---|---|---|
| NSL-KDD | LinearSVC | standard | 75.2 | 78.2 | 77.3 | 75.1 | 7.5 | 62.0 |
| NSL-KDD | LinearSVC | ponderation | 75.3 | 78.3 | 77.4 | 75.3 | 7.6 | 62.4 |
| NSL-KDD | LinearSVC | smote | 75.2 | 78.3 | 77.3 | 75.2 | 7.6 | 62.2 |
| NSL-KDD | NaiveBayes | standard | 56.6 | 73.8 | 61.8 | 52.7 | 0.7 | 24.4 |
| NSL-KDD | NaiveBayes | ponderation | 56.6 | 73.8 | 61.8 | 52.7 | 0.7 | 24.4 |
| NSL-KDD | NaiveBayes | smote | 56.7 | 73.8 | 61.8 | 52.7 | 0.7 | 24.4 |
| UNSW-NB15 | LinearSVC | standard | 81.2 | 86.1 | 79.3 | 79.7 | 40.0 | 98.5 |
| UNSW-NB15 | LinearSVC | ponderation | 83.0 | 84.5 | 81.8 | 82.3 | 29.7 | 93.3 |
| UNSW-NB15 | LinearSVC | smote | 83.2 | 84.7 | 82.1 | 82.5 | 29.4 | 93.5 |
| UNSW-NB15 | NaiveBayes | standard | 55.6 | 75.1 | 59.7 | 49.7 | 0.0 | 19.4 |
| UNSW-NB15 | NaiveBayes | ponderation | 55.6 | 75.1 | 59.7 | 49.7 | 0.0 | 19.4 |
| UNSW-NB15 | NaiveBayes | smote | 55.6 | 75.1 | 59.7 | 49.7 | 0.0 | 19.4 |
| Bot-IoT | LinearSVC | standard | 100.0 | 89.6 | 84.2 | 86.7 | 31.6 | 100.0 |
| Bot-IoT | LinearSVC | ponderation | 99.7 | 51.8 | 99.8 | 53.4 | 0.0 | 99.7 |
| Bot-IoT | LinearSVC | smote | 99.8 | 54.0 | 99.6 | 57.3 | 0.7 | 99.8 |
| Bot-IoT | NaiveBayes | standard | 100.0 | 60.7 | 83.7 | 66.3 | 32.6 | 100.0 |
| Bot-IoT | NaiveBayes | ponderation | 99.9 | 54.1 | 95.2 | 57.4 | 9.5 | 99.9 |
| Bot-IoT | NaiveBayes | smote | 99.9 | 54.0 | 95.2 | 57.3 | 9.5 | 99.9 |

### Mesures globales, multiclasse

| jeu | modele | variante | accuracy | precision_macro | rappel_macro | f1_macro | taux_fausses_alertes | taux_detection |
|---|---|---|---|---|---|---|---|---|
| NSL-KDD | LinearSVC | standard | 74.2 | 73.4 | 53.3 | 55.4 | 7.2 | 63.4 |
| NSL-KDD | LinearSVC | ponderation | 75.1 | 62.2 | 58.1 | 53.2 | 7.7 | 69.2 |
| NSL-KDD | LinearSVC | smote | 78.0 | 65.4 | 65.6 | 59.7 | 9.3 | 76.6 |
| NSL-KDD | NaiveBayes | standard | 47.3 | 50.6 | 43.2 | 33.0 | 39.3 | 57.2 |
| NSL-KDD | NaiveBayes | ponderation | 47.3 | 50.6 | 43.2 | 33.0 | 39.3 | 57.2 |
| NSL-KDD | NaiveBayes | smote | 74.2 | 62.3 | 62.0 | 54.6 | 6.3 | 74.3 |
| UNSW-NB15 | LinearSVC | standard | 68.4 | 33.4 | 37.3 | 33.6 | 38.2 | 97.7 |
| UNSW-NB15 | LinearSVC | ponderation | 65.4 | 40.3 | 58.7 | 40.0 | 42.0 | 99.6 |
| UNSW-NB15 | LinearSVC | smote | 62.0 | 40.0 | 55.7 | 35.6 | 42.4 | 99.8 |
| UNSW-NB15 | NaiveBayes | standard | 22.5 | 32.4 | 28.7 | 9.4 | 54.8 | 50.9 |
| UNSW-NB15 | NaiveBayes | ponderation | 22.3 | 32.4 | 28.7 | 9.4 | 55.4 | 51.0 |
| UNSW-NB15 | NaiveBayes | smote | 28.5 | 31.4 | 30.1 | 11.7 | 43.9 | 51.6 |
| Bot-IoT | LinearSVC | standard | 87.3 | 61.0 | 47.1 | 49.8 | 97.9 | 100.0 |
| Bot-IoT | LinearSVC | ponderation | 86.5 | 53.4 | 54.7 | 50.2 | 93.7 | 100.0 |
| Bot-IoT | LinearSVC | smote | 82.6 | 43.7 | 90.8 | 48.0 | 3.2 | 99.6 |
| Bot-IoT | NaiveBayes | standard | 71.0 | 60.3 | 56.2 | 47.0 | 81.1 | 100.0 |
| Bot-IoT | NaiveBayes | ponderation | 70.9 | 58.8 | 56.5 | 47.0 | 80.0 | 100.0 |
| Bot-IoT | NaiveBayes | smote | 71.9 | 55.8 | 54.8 | 43.2 | 84.2 | 100.0 |

### Rappel par classe, multiclasse, NSL-KDD

| modele | variante | DoS | Probe | R2L | U2R | normal |
|---|---|---|---|---|---|---|
| LinearSVC | standard | 80.7 | 66.0 | 3.0 | 23.9 | 92.8 |
| LinearSVC | ponderation | 80.1 | 67.9 | 11.1 | 38.8 | 92.3 |
| LinearSVC | smote | 80.9 | 72.1 | 33.5 | 50.7 | 90.7 |
| NaiveBayes | standard | 47.5 | 9.8 | 32.4 | 65.7 | 60.7 |
| NaiveBayes | ponderation | 47.5 | 9.8 | 32.4 | 65.7 | 60.7 |
| NaiveBayes | smote | 73.9 | 40.4 | 38.0 | 64.2 | 93.7 |

### Rappel par classe, multiclasse, UNSW-NB15

| modele | variante | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Normal | Reconnaissance | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LinearSVC | standard | 0.0 | 0.0 | 7.3 | 79.2 | 64.5 | 96.2 | 61.8 | 64.1 | 0.0 | 0.0 |
| LinearSVC | ponderation | 59.4 | 4.8 | 47.0 | 48.6 | 63.8 | 96.2 | 58.0 | 67.2 | 59.8 | 81.8 |
| LinearSVC | smote | 60.0 | 18.9 | 18.9 | 45.5 | 61.3 | 96.2 | 57.6 | 32.3 | 84.7 | 81.8 |
| NaiveBayes | standard | 13.9 | 34.3 | 0.4 | 4.7 | 8.8 | 0.1 | 45.2 | 1.0 | 99.2 | 79.5 |
| NaiveBayes | ponderation | 13.9 | 34.3 | 0.4 | 4.7 | 8.8 | 0.1 | 44.6 | 1.0 | 99.2 | 79.5 |
| NaiveBayes | smote | 17.0 | 26.9 | 4.0 | 4.8 | 8.8 | 4.1 | 56.1 | 1.0 | 99.2 | 79.5 |

### Rappel par classe, multiclasse, Bot-IoT

| modele | variante | DDoS | DoS | Normal | Reconnaissance | Theft |
|---|---|---|---|---|---|---|
| LinearSVC | standard | 86.1 | 90.4 | 2.1 | 56.9 | 0.0 |
| LinearSVC | ponderation | 85.0 | 87.9 | 6.3 | 94.3 | 0.0 |
| LinearSVC | smote | 80.6 | 84.0 | 96.8 | 99.0 | 93.8 |
| NaiveBayes | standard | 96.3 | 44.1 | 18.9 | 21.8 | 100.0 |
| NaiveBayes | ponderation | 96.1 | 44.1 | 20.0 | 22.3 | 100.0 |
| NaiveBayes | smote | 97.8 | 44.4 | 15.8 | 22.4 | 93.8 |
