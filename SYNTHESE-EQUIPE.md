# Synthèse de l'équipe : où on en est (22/12/2026)

Ce document met côte à côte les trois travaux du dépôt. Les chiffres viennent des fichiers de chacun, cités à chaque fois. Rien n'a été relancé pour l'écrire.

## 1. Qui a fait quoi

| | Appolinaire | Mame Lesse | Daniel |
|---|---|---|---|
| **Modèles** | DNN et CNN codés à la main (NumPy / CuPy), GBDT (LightGBM) | Arbre de décision, forêts, Extra-Trees, Gradient Boosting | LinearSVC, naïve Bayes ; DNN et CNN de l'article (PyTorch) |
| **Fonctions de coût / remèdes** | CE, Focal Loss, versions pondérées | Pondération, SMOTE, sous-échantillonnage | Pondération, SMOTE ; CE, Focal Loss, CE pondérée, correction après coup (Menon et al., 2021) |
| **Jeux** | NSL-KDD (Bot-IoT en cours) | NSL-KDD, UNSW-NB15 | NSL-KDD, UNSW-NB15, Bot-IoT |
| **Graines** | 3 | 1 (`random_state=42`) | 3 |
| **Plus** | Revue de littérature et plan de test (`research/`) | Décalage train / test, attaques jamais vues, stabilité | Attaques jamais vues, essai témoin α contre γ |
| **Où** | [`travaux/appolinaire/RESULTS.md`](travaux/appolinaire/RESULTS.md) | [`travaux/mame-lesse/README.md`](travaux/mame-lesse/README.md) | [`travaux/daniel/RAPPORT-architectures.md`](travaux/daniel/RAPPORT-architectures.md) |

## 2. Les résultats côte à côte (F1 macro sur le test officiel, en %)

**Attention :** les protocoles diffèrent (voir [`commun/protocole.md`](commun/protocole.md)). Un écart de 2 ou 3 points entre deux colonnes peut venir de là, pas du modèle.

### NSL-KDD

| Modèle | Binaire | Multiclasse | Source |
|---|---|---|---|
| Arbre de décision | 78,8 | 54,1 | Mame Lesse |
| Gradient Boosting (scikit-learn) | | **60,6** | Mame Lesse |
| GBDT (LightGBM) | 78,7 | 57,1 | Appolinaire |
| DNN, CE | 75,9 | 54,9 | Appolinaire |
| DNN, Focal Loss | 74,0 | 53,9 | Appolinaire |
| DNN, CE pondérée | 76,2 | 60,4 | Appolinaire |
| dnn3, CE | **78,9** | 60,3 | Daniel |
| dnn3, Focal Loss | 78,5 | 59,9 | Daniel |
| dnn3, CE pondérée | 77,4 | 57,8 | Daniel |

### UNSW-NB15

| Modèle | Binaire | Multiclasse | Source |
|---|---|---|---|
| Arbre de décision | 86,0 | **49,0** | Mame Lesse |
| dnn3, CE | 85,8 | 45,8 | Daniel |
| dnn3, Focal Loss | 89,5 | 45,5 | Daniel |
| cnn2, Focal Loss | **91,2** | 44,6 | Daniel |

### Bot-IoT

Seul Daniel l'a terminé (DNN seulement, CNN trop lents) : environ 94 en binaire, 93 en multiclasse, Focal Loss et CE à égalité. Le test ne contient que 95 lignes normales et 16 vols de données : ces chiffres sont fragiles. Appolinaire a un run en cours.

## 3. Ce qui concorde

1. **La Focal Loss ne bat pas la CE sur NSL-KDD.** Appolinaire : −1,9 point en binaire, −1,0 en multiclasse. Daniel : écart dans le bruit des graines pour les 12 réseaux testés. Le seul gain net de la Focal Loss est en UNSW-NB15 binaire (+2,7 à +4,4 points, Daniel), et l'essai témoin montre qu'il vient de son α, pas de γ.
2. **Les attaques jamais vues plafonnent tout le monde sur NSL-KDD.** Une attaque d'un type absent de l'entraînement est détectée dans 33,5 % des cas par l'arbre (Mame Lesse), 40 % par dnn3 avec la CE, 49 % au mieux avec la correction après coup (Daniel). Aucun remède au déséquilibre ne comble cet écart.
3. **Rééquilibrer déplace les erreurs, sans ajouter d'information.** SMOTE et la pondération remontent les classes rares et font monter les fausses alertes, chez Mame Lesse comme chez Daniel. Le F1 macro bouge peu, et pas toujours dans le bon sens.
4. **Le boosting est la référence à battre.** Sur NSL-KDD, le GBDT d'Appolinaire égale le meilleur DNN en binaire en quelques secondes. Le Gradient Boosting de Mame Lesse a le meilleur F1 macro multiclasse de tout le tableau (60,6), avec une seule graine.
5. **Les CNN ne valent pas leur coût.** Appolinaire : 3 dépassements de la limite de 12 h sur Kaggle. Daniel : CNN 10 à 45 fois plus lents que les DNN, pour au mieux 1,5 point de plus en UNSW-NB15 binaire.

## 4. Ce qui se contredit (à éclaircir ensemble)

Les deux chaînes DNN d'Appolinaire et de Daniel ont le même réseau (512, 256, 128), le même prétraitement (z-score et one-hot ajustés sur l'entraînement), la même validation (80 / 20 stratifié) et le même critère d'arrêt (F1 macro de validation). Elles diffèrent surtout par l'entraînement : lots de 64 contre 1 024, taux d'apprentissage 10⁻⁴ contre 10⁻³, patience 25 contre 10. Détail dans [`commun/protocole.md`](commun/protocole.md).

1. **La CE pondérée en NSL-KDD multiclasse.** Chez Appolinaire, elle gagne 5,5 points (54,9 → 60,4). Chez Daniel, elle en perd 2,5 (60,3 → 57,8). Les deux finissent vers 60 : l'écart vient surtout de la CE simple (54,9 contre 60,3). Pistes, non testées :
   - les réglages d'entraînement (lots, taux d'apprentissage, patience) ;
   - la forme du poids : `sqrt(n_max / n_c)` chez Appolinaire, `N / (K · N_c)` chez Daniel.
2. **Le DNN binaire NSL-KDD avec la CE** : 75,9 chez Appolinaire, 78,9 chez Daniel. Différences repérées : la couche de sortie (sigmoïde contre softmax à 2 sorties) et les réglages d'entraînement.
3. **Le dernier commit d'Appolinaire évalue sur KDDTest-21** (protocole du laboratoire de l'article). Les autres chiffres utilisent KDDTest+. Ces résultats ne se comparent pas directement.

## 5. Le plan de test d'Appolinaire, à jour

Le plan est dans [`travaux/appolinaire/research/plan_de_test.md`](travaux/appolinaire/research/plan_de_test.md). Ce qui est déjà fait ailleurs dans le dépôt :

| Piste | État | Résultat |
|---|---|---|
| A1 : protocole du laboratoire (KDDTest-21, MinMax) | en cours (Appolinaire) | |
| B1 : correction après coup (logit adjustment) | **fait** (Daniel, τ = 1, sans balayage) | Aide quand le test est moins déséquilibré que l'entraînement (UNSW-NB15 binaire : +3,1 points pour dnn3) et sur les classes rares de NSL-KDD. Fait du tort sur Bot-IoT, où le test garde le même déséquilibre (environ 2 470 attaques ratées en plus). |
| B4 : poids α adaptés aux classes | **en partie** (Daniel) | Essai témoin : α seul donne tout le gain de la Focal Loss en UNSW-NB15 binaire, γ n'ajoute rien. Les α par classe (`1/freq`) restent à tester. |
| C3 : CNN | **fait** (Daniel, PyTorch, NSL-KDD et UNSW-NB15) | Pas de gain qui justifie le coût. |
| B2 (ASL), B3 (DeepIDEA), B5 (CE puis FL), B6, C1, C2, D1, D2 | à faire | |

## 6. Ce qu'il reste à décider ensemble

1. **Un protocole commun**, avant de comparer nos chiffres dans le rapport : les points à trancher sont dans [`commun/protocole.md`](commun/protocole.md). C'est la condition pour que le tableau de la section 2 ait un sens.
2. **Le second article.** Les modalités demandent un second article validé par l'encadrant et une comparaison des deux. Candidats déjà repérés par Appolinaire : ASL (Ridnik, ICCV 2021), DeepIDEA, CE-FL en deux étapes (ICFTIC 2021), LANMAN 2026.
3. **Les pistes à garder** pour la suite, dans le plan de la section 5.
