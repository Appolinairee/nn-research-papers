# Protocole commun : points à trancher ensemble

**État : rien n'est encore décidé.** Ce document liste les choix de chacun aujourd'hui, relevés dans le code, et les questions à trancher pour que nos résultats se comparent. Quand on tranche un point, on écrit la décision dans la dernière colonne, avec la date.

## 1. Données et découpage

| Point | Appolinaire | Mame Lesse | Daniel | Question | Décision |
|---|---|---|---|---|---|
| Test NSL-KDD | KDDTest+ ; KDDTest-21 dans le protocole du laboratoire (dernier commit) | KDDTest+ | KDDTest+ | Lequel sert aux chiffres du rapport ? Les deux ? | |
| Test UNSW-NB15 | (pas encore) | partition officielle | partition officielle | | |
| Bot-IoT | en cours | prévu : tirage stratifié 70 / 30 | version 5 %, tirage stratifié 80 / 20 (graine 42) | Quelle version, quel découpage ? | |
| Validation | 20 % stratifiée de l'entraînement (graine 42) | 20 % de l'entraînement pour le balayage de profondeur ; arbres de base sans validation | 20 % stratifiée de l'entraînement (graine 42) | Garder 80 / 20 stratifié pour tous les modèles réglés ? | |

## 2. Prétraitement

| Point | Appolinaire | Mame Lesse | Daniel | Question | Décision |
|---|---|---|---|---|---|
| Variables catégorielles | encodage 0/1 (one-hot) + case « inconnue » ; sans cette case dans le protocole du laboratoire | encodage ordinal (inconnue → −1) | encodage 0/1, modalités inconnues ignorées | Un encodage par famille de modèles (0/1 pour les réseaux et modèles linéaires, ordinal pour les arbres) ? | |
| Variables numériques | standardisation ajustée sur l'entraînement ; MinMax ajusté séparément sur l'entraînement et le test dans le protocole du laboratoire | aucune (inutile pour les arbres) | standardisation ajustée sur l'entraînement | | |

## 3. Entraînement des réseaux

| Point | Appolinaire | Daniel | Question | Décision |
|---|---|---|---|---|
| Réseau | 512, 256, 128 (tableau 2 de l'article) | idem, et dnn1 à dnn3, cnn1 à cnn3 | | |
| Optimiseur | Adam, 10⁻³ | Adam, 10⁻³ | | |
| Taille des lots | 128 | 1 024 | Une seule valeur pour tous ? C'est une piste pour expliquer nos écarts (synthèse, § 4). | |
| Arrêt anticipé | 10 epochs sans progrès du F1 macro de validation, 100 au plus | idem | | |
| Sortie binaire | sigmoïde + BCE | softmax à 2 sorties + CE | | |
| Focal Loss | γ = 2 ; α réglable (1,0 par défaut dans la configuration) | γ = 2, α = 0,25 comme l'article | Quel α pour les chiffres « reproduction » ? | |
| Poids de la CE pondérée | `sqrt(n_max / n_c)` | `N / (K · N_c)` | Une forme commune, ou les deux comparées ? | |

## 4. Graines et mesures

| Point | Appolinaire | Mame Lesse | Daniel | Question | Décision |
|---|---|---|---|---|---|
| Graines | 3 | 1 (42) | 3 (0, 1, 2) | Combien, et lesquelles ? | |
| Mesure principale | F1 macro | F1 macro | F1 macro | | |
| Mesures en plus | exactitude | exactitude, exactitude équilibrée, détection, fausses alertes | exactitude, rappel macro, détection, fausses alertes, rappel par classe | Quelle liste minimale pour tous ? | |
| Écart « significatif » | moyenne ± écart type | | « séparés » : toutes les graines d'une variante au-dessus de toutes celles de l'autre | Quel critère commun ? | |
