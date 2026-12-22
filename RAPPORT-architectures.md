# Rapport : profondeur, architecture et Focal Loss, confrontés à l'article

Projet scientifique S7, groupe 40. Expériences lancées dans la nuit du 21 au 22/12/2026, analysées le 22/12.
Tous les chiffres : `resultats/ARCHITECTURES.md` (produit par `outils/agreger_architectures.py`).
Tableaux 6 et 7 de l'article, recopiés : `resultats/article_exactitude.csv`.
Rapports précédents : `RAPPORT-tests-classiques.md` (modèles classiques), `RAPPORT-complements.md` (réseau, plan 2 × 2).

> **État :** NSL-KDD est complet. UNSW-NB15 tournait encore au moment d'écrire (section 4). Bot-IoT n'a pas été lancé (section 7).

## 1. En bref

1. **Sur NSL-KDD, la Focal Loss ne bat jamais la CE de façon nette.** 12 cas comparés (6 réseaux × 2 tâches) : dans les 12, l'écart reste plus petit que l'écart entre graines. Écart moyen : +0,3 point de F1 macro.
2. **L'article ne montre pas non plus que la Focal Loss gagne.** Dans ses propres tableaux 6 et 7, la Focal Loss bat la CE en exactitude dans 16 cas sur 36 seulement. Son texte affirme un gain « de 5 % au maximum » sur Bot-IoT avec trois couches, alors que son tableau 6 donne l'inverse (CE 78,4 %, Focal Loss 75,3 %).
3. **La profondeur et les couches de convolution n'apportent rien sur NSL-KDD.** Le meilleur F1 macro en binaire vient du réseau le plus petit (dnn1, 79,5). Les CNN font au mieux jeu égal, avec 30 fois plus de temps de calcul.
4. **Le vrai problème de NSL-KDD est ailleurs : les attaques jamais vues.** Le même réseau détecte 77 à 85 % des attaques d'un type vu à l'entraînement, et 34 à 49 % des attaques d'un type jamais vu. Aucune fonction de coût ne comble cet écart.
5. **Ce qui aide vraiment les classes rares coûte zéro entraînement : corriger les scores après coup** (« CE ajustée »). En multiclasse, elle fait passer la détection des attaques R2L vues de 13 à 44 %, et celle des U2R vues de 49 à 77 %. Le prix : plus de fausses alertes (5,8 % contre 4,0 % pour dnn3).
6. **Nos résultats se reproduisent.** Le réseau dnn3 redonne au dixième près les chiffres du 18/12 (section 6).

## 2. La question posée

L'article affirme deux choses :
- la Focal Loss (FL) fait mieux que l'entropie croisée (CE) quand les classes sont déséquilibrées ;
- elle marche le mieux dans un réseau profond (« at a deep layer »).

Il le montre avec deux familles de réseaux, chacune à 1, 2 et 3 couches, sur trois jeux de données, avec **une seule exécution par case** et en ne donnant que l'exactitude (accuracy).

Notre objectif : refaire la même grille, mais de façon à pouvoir trancher.
- **3 graines par case**, pour savoir si un écart dépasse le hasard de l'entraînement.
- **Le F1 macro en plus de l'exactitude.** L'exactitude est dominée par les grandes classes. Le F1 macro donne le même poids à chaque classe, donc il voit les classes rares.
- **Les découpages officiels** entraînement / test des jeux.
- **Deux façons de traiter le déséquilibre en plus de la FL**, pour savoir si γ est vraiment le bon levier.

## 3. Ce qui a été fait

### 3.1 Les réseaux (ceux des tableaux 2 et 3 de l'article)

| Nom | Ce que c'est | Paramètres (NSL-KDD, binaire) |
|---|---|---|
| dnn1, dnn2, dnn3 | Réseau dense : couches de 512, 256 puis 128 neurones, ReLU, dropout de 1 % après la 2e et la 3e couche. « dnnk » garde les k premières couches. | 64 000 à 227 000 |
| cnn1, cnn2, cnn3 | Réseau convolutif 1D : 256, 128 puis 64 filtres de taille 3, réduction (MaxPool) après la 2e et la 3e convolution, puis une couche dense de 128 et un dropout de 20 %. « cnnk » garde les k premières convolutions. | 370 000 à 4 000 000 |

Un **réseau convolutif** fait glisser un petit filtre le long des variables d'entrée. Il est fait pour des données où l'ordre et le voisinage comptent (le son, l'image). Ici, les variables d'une connexion réseau sont rangées dans un ordre arbitraire : rien ne garantit qu'un filtre y trouve un motif utile.

### 3.2 Les quatre fonctions de coût

| Nom | Ce que c'est |
|---|---|
| `ce` | Entropie croisée simple. |
| `focale` | Focal Loss de l'article (γ = 2, α = 0,25). γ réduit le poids des exemples déjà bien classés. |
| `ce_ponderee` | Entropie croisée où chaque classe pèse à l'inverse de sa taille (a_c = N / (K · N_c)). |
| `ce_ajustee` | **Aucun nouvel entraînement** : on reprend le réseau `ce`, et au moment de décider on retire à chaque score le logarithme de la part de la classe dans l'entraînement. Une classe rare reçoit donc un coup de pouce. Méthode de Menon et al., *Long-tail learning via logit adjustment*, ICLR 2021. |

### 3.3 Le reste

Identique au 18/12 : Adam (écrit à la main et vérifié contre PyTorch), taux 10⁻³, lots de 1 024, jusqu'à 100 epochs avec arrêt après 10 epochs sans progrès du F1 macro de validation, 80 % / 20 % de l'entraînement pour apprendre / valider.

Par jeu : 6 réseaux × 3 fonctions de coût entraînées × 3 graines × 2 tâches = **108 entraînements**, plus 36 évaluations `ce_ajustee` qui ne coûtent rien.

## 4. Résultats

### 4.1 NSL-KDD : la Focal Loss contre la CE

Écart focale − ce, en points. « Séparés » : les 3 graines d'une variante sont toutes au-dessus des 3 graines de l'autre.

| Réseau | Binaire, F1 macro (nous) | Binaire, exactitude (article) | Multiclasse, F1 macro (nous) | Multiclasse, exactitude (article) |
|---|---|---|---|---|
| dnn1 | +1,0 (non séparés) | +0,3 | −0,7 (non séparés) | −0,1 |
| dnn2 | +0,1 (non séparés) | +1,9 | −1,4 (non séparés) | +0,4 |
| dnn3 | −0,4 (non séparés) | +3,2 | −0,4 (non séparés) | −1,6 |
| cnn1 | 0,0 (non séparés) | 0,0 | +1,9 (non séparés) | +0,9 |
| cnn2 | −0,5 (non séparés) | +1,4 | +1,8 (non séparés) | −0,1 |
| cnn3 | +0,3 (non séparés) | +1,2 | +1,4 (non séparés) | −0,8 |

Ce qu'on lit :
- **Aucun écart n'est séparé.** D'une graine à l'autre, l'exactitude de la CE varie de 1,1 à 2,6 points sur un même réseau. Les écarts de l'article (une exécution par case) sont de cette taille : ils ne prouvent rien seuls.
- **Pas d'effet de la profondeur.** Écart moyen focale − ce : +0,5 à 1 couche, 0,0 à 2 couches, +0,3 à 3 couches.
- **Le plus gros écart de l'article sur NSL-KDD** (dnn3 binaire, +3,2 points) ne se retrouve pas chez nous (−0,4).

### 4.2 NSL-KDD : quel réseau

F1 macro moyen sur toutes les fonctions de coût :

| Tâche | dnn1 | dnn2 | dnn3 | cnn1 | cnn2 | cnn3 |
|---|---|---|---|---|---|---|
| Binaire | **79,5** | 79,1 | 78,5 | 78,3 | 78,0 | 77,9 |
| Multiclasse | 58,9 | 58,9 | 58,6 | **59,6** | 59,0 | 56,4 |
| Temps moyen d'un entraînement | 7 s | 8 s | 9 s | 68 s | 238 s | 257 s |

- En binaire, **le réseau le plus simple est le meilleur**.
- En multiclasse, cnn1 fait un peu mieux, de moins d'un point, dans le bruit des graines.
- **Notre exactitude est plus basse que celle de l'article pour les CNN en binaire** (78 % contre 83 à 85 %). Pour les DNN et en multiclasse, nous sommes proches (écart de 1 à 3 points dans les deux sens). L'article ne précise ni son découpage validation, ni son prétraitement exact, ni son nombre d'epochs : on ne peut pas savoir d'où vient l'écart.

### 4.3 UNSW-NB15

*En cours au moment d'écrire. Les tableaux complets seront dans `resultats/ARCHITECTURES.md` dès que le run aura fini.*

## 5. Les attaques jamais vues (NSL-KDD, réseau dnn3)

Le test de NSL-KDD contient des types d'attaques qui n'existent pas dans l'entraînement (par exemple `mscan`, `apache2`, `snmpguess`). Le travail sur les arbres de décision d'un camarade l'avait déjà relevé (16,6 % du test). On a donc séparé, pour chaque famille d'attaques, les lignes d'un type **vu** à l'entraînement et celles d'un type **jamais vu**.

« Détection » : part des attaques classées comme attaque (n'importe laquelle), pas comme trafic normal. Moyenne sur 3 graines, en %.

**Toutes familles confondues :**

| Tâche | Variante | Types vus | Types jamais vus |
|---|---|---|---|
| Binaire | ce | 76,8 | 39,9 |
| Binaire | focale | 75,9 | 42,1 |
| Binaire | ce_ponderee | 76,0 | 33,6 |
| Multiclasse | ce | 77,0 | 41,8 |
| Multiclasse | focale | 76,9 | 38,6 |
| Multiclasse | ce_ponderee | 82,4 | 38,4 |
| Multiclasse | **ce_ajustee** | **85,0** | **48,7** |

**Par famille, en multiclasse :**

| Famille | Statut | Nombre | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|---|---|
| DoS | vu | 5 741 | 99,2 | 98,7 | 99,1 | 99,4 |
| DoS | jamais vu | 1 717 | 38,4 | 33,4 | 26,0 | 44,8 |
| Probe | vu | 1 106 | 90,0 | 91,6 | 91,0 | 92,0 |
| Probe | jamais vu | 1 315 | 65,7 | 62,4 | 71,7 | 72,6 |
| R2L | vu | 2 199 | 13,0 | 13,3 | 34,7 | 43,7 |
| R2L | jamais vu | 688 | 5,3 | 6,6 | 5,4 | 12,2 |
| U2R | vu | 37 | 48,6 | 51,4 | 67,6 | 76,6 |
| U2R | jamais vu | 30 | 33,3 | 24,4 | 52,2 | 60,0 |

Ce qu'on lit :
- **Un type jamais vu est détecté environ deux fois moins bien qu'un type vu**, quelle que soit la fonction de coût. C'est la principale cause de l'écart entre la validation (99,7 % de F1 macro en binaire) et le test (78,5 %).
- **Même les R2L vus sont mal détectés** (13 % avec la CE). Les R2L du test ressemblent peu à ceux de l'entraînement, même à type égal : le problème n'est pas seulement la nouveauté du type.
- **La Focal Loss ne fait pas mieux que la CE**, ni sur les vus, ni sur les jamais vus.
- **La correction après coup fait le plus de bien**, surtout aux classes rares (R2L, U2R). Elle ne coûte aucun entraînement, mais elle augmente les fausses alertes : on choisit un autre point de fonctionnement, on ne fabrique pas un meilleur modèle.

## 6. Contrôle de reproductibilité

Le réseau dnn3, avec les mêmes graines, redonne exactement les F1 macro de l'expérience du 18/12 sur NSL-KDD (6 cas sur 6, au dixième de point). Le code de la grille et celui du 18/12 calculent donc la même chose.

## 7. Limites et ce qui reste

- **UNSW-NB15** : en cours (section 4.3).
- **Bot-IoT n'a pas été lancé.** Les CNN sont trop lents sur ses 2,3 millions de lignes : la grille complète aurait dépassé le budget de calcul. Une version réduite aux DNN prendrait environ 45 minutes de GPU. Sur processeur, il faudrait environ 9 h pour dnn3 seul.
- **Coût réel en GPU : environ 13 h**, au lieu des 5 h prévues (NSL-KDD environ 4 h, UNSW-NB15 plus de 8 h, attaques jamais vues 3 minutes). L'estimation s'est trompée sur les CNN, 30 fois plus lents que les DNN. Le quota Kaggle est de 30 h par semaine.
- **Trois graines** suffisent à voir qu'un écart est dans le bruit. Elles ne suffisent pas à mesurer un petit écart réel (moins d'un point).
- **Écart avec l'article sur les CNN** : non expliqué, faute de détails dans l'article.

## 8. Où se positionner

Ce qui a de la valeur, d'après nos résultats :
1. **Mesurer le hasard avant de conclure.** L'article compare des écarts de 1 à 3 points sur une exécution. Nos graines varient d'autant. C'est la critique la plus solide qu'on peut faire.
2. **Le déséquilibre se traite mieux par le choix du point de fonctionnement que par γ.** La correction après coup (Menon et al., 2021) aide les classes rares plus que la Focal Loss, sans réentraîner.
3. **Le vrai obstacle sur NSL-KDD est la nouveauté des attaques**, pas le déséquilibre. Aucune fonction de coût ne le règle. C'est un pont naturel vers le travail du camarade sur les arbres de décision, qui trouve le même phénomène.
4. **Un réseau plus gros ou convolutif ne sert à rien ici.** Le plus simple fait aussi bien, beaucoup plus vite.

## 9. Fichiers

| Fichier | Contenu |
|---|---|
| `notebooks/architectures.py` | Le code (grille et mode « attaques jamais vues »). |
| `kaggle/<jeu>-architectures/`, `kaggle/nslkdd-nouveaute/` | Les notebooks envoyés sur Kaggle. |
| `resultats/architectures/<jeu>/` | Résultats bruts : `resultats.csv`, `par_classe.csv`, `matrices.json`, `historiques.json`. |
| `resultats/nouveaute/nslkdd/nouveaute.csv` | Détection par famille, types vus et jamais vus. |
| `resultats/ARCHITECTURES.md` | Tous les tableaux agrégés. |
| `resultats/article_exactitude.csv` | Tableaux 6 et 7 de l'article. |
| `outils/agreger_architectures.py` | Le script qui produit `ARCHITECTURES.md`. |
