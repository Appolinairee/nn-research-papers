# Plan des tests classiques : LinearSVC et naïve Bayes

Projet scientifique S7, groupe 40. Part de Daniel dans le plan d'équipe du 3/11. Plan rédigé le 18/12/2026.

## 1. Pourquoi ces tests

L'article de Mulyanto et al. (2021) compare la Focal Loss à la CE simple et à SMOTE. Notre synthèse intermédiaire lui reproche deux manques :

1. **aucune CE pondérée de référence**, donc impossible de savoir si le gain vient de la modulation par γ ou de la simple pondération des classes ;
2. **aucun rappel par classe**, donc impossible de savoir si les classes rares (U2R, R2L, Theft…) sont mieux détectées.

Ces tests apportent une matière qui répond aux deux :

- la variante **pondération** joue, pour les modèles classiques, le rôle de la CE pondérée ;
- chaque résultat est publié **classe par classe**, avec le taux de fausses alertes.

Ils servent aussi de **ligne de base**, c'est-à-dire du score à battre : si un modèle linéaire pondéré fait aussi bien qu'un réseau profond avec Focal Loss sur une classe rare, c'est un argument dans la comparaison.

## 2. Grille des expériences

| Axe | Valeurs |
|---|---|
| Jeux de données | NSL-KDD, UNSW-NB15, Bot-IoT |
| Tâches | binaire (normal / attaque), multiclasse (catégorie) |
| Modèles | LinearSVC, naïve Bayes gaussien |
| Variantes | standard, pondération (`balanced`), SMOTE (entraînement seulement) |
| Répétitions | SMOTE : 3 graines (0, 1, 2) ; autres variantes : 1 (déterministes) |

Total : 3 jeux × 2 tâches × 2 modèles × (1 + 1 + 3) = **60 entraînements**.

## 3. Choix de protocole (à harmoniser avec le groupe)

- **Découpage** : découpage officiel entraînement / test de chaque jeu. Pour Bot-IoT, les fichiers 5 % sont découpés 80/20 en gardant les proportions de chaque catégorie (graine 42), comme le découpage officiel.
- **Version de Bot-IoT** : la version « 5 % » (environ 3,7 millions de lignes), réduite aux **10 meilleures caractéristiques** désignées par les auteurs du jeu, plus le protocole. Les adresses IP et les ports sont écartés, parce qu'ils identifient les machines attaquantes au lieu de décrire un comportement. L'article annonce 3,1 millions d'instances et 15 caractéristiques ; nous en avons 3,67 millions : ce n'est donc pas exactement la même extraction, et les chiffres ne sont pas directement comparables à ceux de l'article.
- **Prétraitement** : encodage one-hot des catégorielles, centrage-réduction des numériques, tous deux appris sur l'entraînement seulement.
- **Hyperparamètres** : valeurs par défaut (C = 1 pour LinearSVC), sans réglage. Il n'y a donc pas de jeu de validation : c'est une ligne de base, pas un modèle optimisé.
- **Mesures** : exactitude ; précision, rappel et F1 en moyennes macro et pondérée ; rappel, précision et F1 par classe ; taux de fausses alertes ; taux de détection ; matrice de confusion ; temps d'entraînement.

## 4. Où et comment

- **Kaggle**, un notebook par jeu de données (session CPU, 30 Go de mémoire, sans accès internet). Les jeux de données sont déjà hébergés sur Kaggle.
- Source unique : `notebooks/tests_classiques.py`. `outils/construire_notebooks.py` en tire les trois notebooks de `kaggle/`.
- Les résultats reviennent dans `resultats/<jeu>/` (fichiers CSV et JSON), puis sont agrégés dans un tableau commun aux trois jeux.

## 5. Étapes

| # | Étape | État |
|---|---|---|
| 1 | Notebook écrit et testé à blanc sur de fausses données (3 formats) | fait le 18/12 |
| 2 | Vérifier les fichiers exacts des jeux Kaggle (noms, en-têtes) | fait le 18/12 (noms inversés sur le miroir UNSW, corrigé dans le chargeur) |
| 3 | Lancer NSL-KDD (le plus petit, sert de contrôle), puis UNSW-NB15, puis Bot-IoT | fait le 18/12 (59 exécutions sur 60 convergées) |
| 4 | Récupérer les résultats et construire le tableau commun | fait le 18/12 : `resultats/TABLEAUX.md` |
| 5 | Rapport court : ce qu'on observe, ce que ça dit des deux limites de l'article | fait le 18/12 : `RAPPORT-tests-classiques.md` |

## 6. Limites connues, à garder en tête pour le rapport

- SMOTE interpole aussi les colonnes one-hot (valeurs intermédiaires). C'est la pratique courante, mais ces exemples synthétiques ne sont pas tous réalistes.
- En binaire sur Bot-IoT, la classe rare est le trafic **normal** (quelques centaines de lignes contre des millions d'attaques) : SMOTE y fabrique des millions de lignes « normales » à partir de quelques centaines.
- Le test de NSL-KDD contient des attaques jamais vues à l'entraînement : une partie de l'erreur vient de la nouveauté, pas du déséquilibre.
- Modèles sans réglage : les scores sont des lignes de base, pas les meilleurs possibles.

## 7. Compléments lancés le 18/12 (au soir)

| Expérience | Ce qu'elle teste | Où | État |
|---|---|---|---|
| Réglage de C (LinearSVC) | Un modèle linéaire mieux réglé change-t-il les conclusions ? C choisi parmi 0,001 à 10 sur une validation (20 % de l'entraînement, F1 macro), puis mesure unique sur le test | mode `reglage_c` de `notebooks/tests_classiques.py`, sorties `reglage_c/<jeu>/` | fait le 19/12 : conclusions inchangées (RAPPORT-complements.md, section 5) |
| Réseau de neurones, plan 2 × 2 | Sépare γ (modulation de la Focal Loss) et le rééquilibrage des classes : `ce`, `ce_ponderee`, `focale` (α = 0,25 comme l'article), `focale_ponderee` ; DNN de l'article, 3 graines, arrêt anticipé | `notebooks/reseau.py`, sorties `reseau/<jeu>/` | fait le 18/12 (RAPPORT-complements.md) |

Le chargement, le prétraitement et les mesures sont partagés par tous les notebooks (`notebooks/commun.py`) : les trois familles de résultats sont donc directement comparables.
