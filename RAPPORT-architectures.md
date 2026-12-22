# Rapport : profondeur, architecture et Focal Loss, confrontés à l'article

Projet scientifique S7, groupe 40. Expériences lancées dans la nuit du 21 au 22/12/2026 (NSL-KDD, UNSW-NB15) et le matin du 22/12 (Bot-IoT), analysées le 22/12.
Tous les chiffres : `resultats/ARCHITECTURES.md` (produit par `outils/agreger_architectures.py`).
Tableaux 6 et 7 de l'article, recopiés : `resultats/article_exactitude.csv`.
Rapports précédents : `RAPPORT-tests-classiques.md` (modèles classiques), `RAPPORT-complements.md` (réseau, plan 2 × 2).

> **État :** NSL-KDD et UNSW-NB15 sont complets. Bot-IoT est fait avec les 3 DNN seulement : les CNN y sont trop lents (section 7).

## 1. En bref

Trois mots reviennent partout :
- **F1 macro** : la moyenne, classe par classe, d'un score qui combine les attaques trouvées et les alertes justes. Chaque classe compte autant, même une classe rare.
- **Graine** : le nombre qui fixe le hasard d'un entraînement (poids de départ, ordre des lots). Chaque case est entraînée avec 3 graines.
- **Séparés** : les 3 graines d'une variante sont toutes au-dessus (ou toutes en dessous) des 3 graines de l'autre. Sinon, l'écart est « dans le bruit » : le hasard de l'entraînement suffit à l'expliquer.

1. **La Focal Loss ne bat la CE de façon nette que dans un seul cadre : UNSW-NB15 en binaire.** Sur 30 cas comparés (NSL-KDD et UNSW-NB15 : 2 tâches × 6 réseaux ; Bot-IoT : 2 tâches × 3 DNN), elle est nettement au-dessus dans 4 cas, tous là (+2,7 à +4,4 points de F1 macro), nettement en dessous dans 1, et dans le bruit des graines dans les 25 autres. Sur NSL-KDD et Bot-IoT : jamais.
2. **Ce gain vient de α, pas de γ (vérifié par un essai témoin).** En UNSW-NB15, les attaques font 68 % de l'entraînement et 55 % du test. La Focal Loss de l'article donne 3 fois plus de poids au trafic normal (α), et les fausses alertes passent de 27 % à 15 ou 18 %. La même perte avec α mais sans γ donne le même F1 macro (88,9 contre 88,8 pour dnn3, à moins d'un point pour dnn2) : γ n'ajoute rien. La correction après coup, qui ne demande aucun entraînement, fait aussi bien (89,1 à 89,4).
3. **L'article ne montre pas non plus que la Focal Loss gagne.** Dans ses propres tableaux 6 et 7, la Focal Loss bat la CE en exactitude dans 16 cas sur 36 seulement. Son texte dit que la Focal Loss « outperformed DNN CE by a maximum of 5% in three layers using the Bot-IoT dataset » (p. 10), alors que son tableau 6 donne, pour dnn3 en binaire sur Bot-IoT, une perte de 3 points (CE 78,4 %, Focal Loss 75,3 %) et, en multiclasse, un gain de 0,05 point.
4. **La profondeur et les couches de convolution n'apportent presque rien.** Sur NSL-KDD, le plus petit réseau (dnn1) fait aussi bien que les autres, beaucoup plus vite. Sur UNSW-NB15, les CNN à 2 et 3 couches gagnent environ 1,5 point en binaire et perdent un peu en multiclasse. Les CNN coûtent 10 à 45 fois plus de temps de calcul que les DNN.
5. **Sur NSL-KDD, deux obstacles pèsent autant l'un que l'autre : les attaques jamais vues et les attaques R2L.** Le même réseau détecte 76 à 85 % des attaques d'un type vu à l'entraînement, et 34 à 49 % des attaques d'un type jamais vu. Environ la moitié des attaques ratées sont d'un type jamais vu ; l'autre moitié est surtout faite d'attaques R2L (prise de contrôle à distance) pourtant d'un type connu. Aucune fonction de coût ne comble l'écart sur les types jamais vus.
6. **Ce qui aide vraiment les classes rares coûte zéro entraînement : corriger les scores après coup** (« CE ajustée »). En multiclasse, elle fait passer la détection des attaques R2L vues de 13 à 44 %, et celle des U2R vues de 49 à 77 %. Le prix : plus de fausses alertes (5,8 % contre 4,0 % pour dnn3), et un F1 macro qui baisse de 4 points (56 contre 60), parce que les alertes en plus sont souvent fausses. On choisit un autre compromis, on n'obtient pas un meilleur modèle.
7. **Sur Bot-IoT, rééquilibrer fait du tort.** Le test y garde le déséquilibre de l'entraînement (99,99 % d'attaques, 95 lignes normales sur 733 705). La CE simple rate environ 17 attaques et lève 7 fausses alertes. La correction après coup supprime ces 7 fausses alertes, mais fait rater environ 2 470 attaques : le F1 macro tombe de 94 à 55. Déplacer le point de fonctionnement n'aide donc que si le test est moins déséquilibré que l'entraînement, comme en UNSW-NB15.
8. **Nos résultats se reproduisent.** Le réseau dnn3 redonne au dixième près les chiffres du 18/12, sur les trois jeux (section 6).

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

Par jeu : 6 réseaux × 3 fonctions de coût entraînées × 3 graines × 2 tâches = **108 entraînements**, plus 36 évaluations `ce_ajustee` qui ne coûtent rien. Sur Bot-IoT, 3 réseaux seulement : 54 entraînements et 18 évaluations.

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

- En binaire, **le réseau le plus simple est aussi bon que les autres**, et le plus rapide (les écarts sont plus petits que le bruit des graines).
- En multiclasse, cnn1 fait un peu mieux, de moins d'un point, dans le bruit des graines.
- **Notre exactitude est plus basse que celle de l'article pour les CNN en binaire** (78 % contre 83 à 85 %). Pour les DNN en binaire, nous sommes aussi toujours en dessous, de 2 à 5,5 points (dnn3 focale : 78,5 contre 84,0). En multiclasse, nous sommes proches, à 3,4 points au plus, dans les deux sens. L'article ne précise ni son découpage validation, ni son prétraitement exact, ni son nombre d'epochs : on ne peut pas savoir d'où vient l'écart.

### 4.3 UNSW-NB15

**Binaire : le seul cadre où la Focal Loss gagne nettement.** F1 macro, moyenne sur 3 graines :

| Réseau | ce | focale | ce_ponderee | ce_ajustee | focale − ce | Séparés ? | Exactitude focale − ce (article) |
|---|---|---|---|---|---|---|---|
| dnn1 | 85,8 | 87,3 | 87,6 | 89,2 | +1,5 | non | +0,4 |
| dnn2 | 86,1 | 88,8 | 86,6 | 89,3 | +2,7 | oui | +0,8 |
| dnn3 | 85,8 | 89,5 | 87,4 | 88,9 | +3,7 | oui | 0,0 |
| cnn1 | 85,2 | 83,1 | 86,8 | 89,7 | −2,1 | non | +1,1 |
| cnn2 | 86,8 | **91,2** | 89,5 | 90,7 | +4,4 | oui | +2,0 |
| cnn3 | 86,9 | 91,0 | 89,0 | 90,3 | +4,1 | oui | −0,2 |

**Pourquoi.** La part des attaques n'est pas la même dans l'entraînement (68 %) et dans le test (55 %). Un réseau entraîné avec la CE simple apprend « en cas de doute, c'est une attaque » : il déclenche 27 % de fausses alertes sur le trafic normal du test. Trois façons de corriger ce biais :

| Réseau | Fausses alertes ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn3 | 27,1 | 15,8 | 22,1 | 17,8 |
| cnn2 | 25,9 | 14,9 | 19,1 | 15,3 |
| cnn3 | 25,4 | 15,1 | 20,9 | 16,2 |

- La Focal Loss de l'article donne au trafic normal un poids de 0,75 et aux attaques un poids de 0,25 (son α). C'est ce poids, et non γ, qui pousse le réseau vers « normal ». L'essai témoin ci-dessous le montre.

**Essai témoin : α sans γ.** Perte `ce_alpha` : les poids α de l'article, avec γ = 0. Seul γ la sépare de la Focal Loss. Lancé le 22/12 sur la carte graphique locale (RTX 3050), avec la CE et la Focal Loss refaites à côté pour comparer sur la même machine. F1 macro, en %, par graine :

| Réseau | Graine | ce | ce_alpha (α, γ = 0) | focale (α, γ = 2) | ce_ajustee |
|---|---|---|---|---|---|
| dnn2 | 0 | 86,4 | 89,0 | 89,0 | 89,8 |
| dnn2 | 1 | 84,9 | 86,9 | 89,0 | 88,7 |
| dnn2 | 2 | 85,7 | 88,3 | 88,4 | 88,8 |
| dnn3 | 0 | 85,8 | 88,9 | 89,4 | 89,2 |
| dnn3 | 1 | 85,7 | 89,2 | 88,9 | 89,2 |
| dnn3 | 2 | 86,4 | 88,7 | 88,3 | 90,0 |
| **Moyenne dnn2** | | 85,7 | 88,0 | 88,8 | 89,1 |
| **Moyenne dnn3** | | 85,9 | 88,9 | 88,8 | 89,4 |

- **ce_alpha contre ce** : séparés pour les deux réseaux (les 3 graines de ce_alpha au-dessus des 3 de la CE). α seul fait tout le gain.
- **focale contre ce_alpha** : dans le bruit pour les deux réseaux. γ n'ajoute rien de mesurable.
- Fausses alertes : 27,2 % (ce), 17,8 à 19,0 % (ce_alpha), 17,9 à 18,2 % (focale).
- Sur cette machine, la CE et la Focal Loss ne redonnent pas exactement les chiffres de Kaggle (écart de 0 à 0,7 point en moyenne) : la carte graphique et les versions de PyTorch et de scikit-learn diffèrent. Les écarts restent plus petits que le bruit des graines, et la comparaison se fait sur la même machine.
- La correction après coup obtient presque le même effet sans réentraîner. Son F1 macro reste à moins d'un point de celui de la Focal Loss pour dnn3, cnn2 et cnn3, et il le dépasse pour dnn1, dnn2 et cnn1.
- Le 18/12, on avait déjà vu ce +3,7 sur dnn3. La grille montre un effet net dès 2 couches. À 1 couche, c'est non concluant : +1,5 non séparé pour dnn1, et une graine ratée pour cnn1. C'est le seul endroit où « la profondeur aide la Focal Loss » se vérifie en partie.
- Une graine de cnn1 avec la Focal Loss a mal convergé (écart type 7,6 points) : c'est le seul échec d'entraînement visible de la grille. Sans elle, la Focal Loss vaudrait environ 87,5 pour cnn1, contre 85,2 pour la CE.

**Multiclasse : rien ne bat la CE simple.**

| Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|
| dnn2 | **45,9** | 45,6 | 42,6 | 40,8 |
| dnn3 | 45,8 | 45,5 | 42,3 | 41,2 |
| cnn2 | 45,3 | 44,6 | 41,6 | 42,6 |
| cnn3 | 44,9 | 43,6 | 41,8 | 41,7 |

- La Focal Loss est dans le bruit pour 5 réseaux, nettement en dessous pour cnn3 (−1,3).
- dnn1 et cnn1 (non montrés) sont aussi dans le bruit : 44,2 contre 44,2, et 41,8 contre 41,7 pour la CE contre la Focal Loss.
- Rééquilibrer (pondérée ou ajustée) remonte le rappel macro (la moyenne, classe par classe, de la part des lignes bien reconnues) de 48 à 62 %. Le prix : 40 à 42 % de fausses alertes au lieu de 23 à 30 %, et le F1 macro baisse.
- Notre exactitude est proche de celle de l'article (73 à 76 % contre 72 à 76 %).

**Temps de calcul.** Un entraînement prend 9 à 14 s pour un DNN, 170 à 600 s pour un CNN. Le run UNSW-NB15 a pris 6 h 41 de GPU, dont environ 6 h 30 pour les CNN.

### 4.4 Bot-IoT (DNN seulement)

**Ce qui rend ce jeu particulier.** Le test compte 733 705 lignes, dont 733 610 attaques, 95 lignes normales et, en multiclasse, 16 vols de données (Theft). Le découpage est stratifié : le test garde exactement les parts de l'entraînement. Une ligne normale vaut donc environ 1 point de rappel sur la classe « normal », et une ligne de vol environ 6 points sur la classe « Theft ». Les chiffres sur ces deux classes sont fragiles.

**F1 macro, moyenne sur 3 graines :**

| Tâche | Réseau | ce | focale | ce_ponderee | ce_ajustee |
|---|---|---|---|---|---|
| Binaire | dnn1 | 93,8 | 94,0 | 79,6 | 55,1 |
| Binaire | dnn2 | **94,4** | **94,6** | 80,9 | 66,7 |
| Binaire | dnn3 | 93,9 | 93,4 | 75,9 | 54,8 |
| Multiclasse | dnn1 | 91,5 | 90,9 | 76,5 | 61,0 |
| Multiclasse | dnn2 | **93,2** | 92,5 | 73,9 | 64,4 |
| Multiclasse | dnn3 | 92,8 | 91,9 | 77,0 | 69,3 |

- **Focal Loss contre CE : dans le bruit dans les 6 cas** (de −0,9 à +0,3 point).
- **La profondeur n'aide pas** : dnn2 est en tête de moins d'un point, dans le bruit.

**Pourquoi rééquilibrer fait du tort ici.** Binaire, dnn3, moyenne sur 3 graines :

| Variante | Attaques ratées (sur 733 610) | Fausses alertes (sur 95 normales) |
|---|---|---|
| ce | 17 | 7,3 |
| focale | 19 | 7,7 |
| ce_ponderee | 176 | 1,0 |
| ce_ajustee | 2 473 | 0 |

- La correction après coup retire à chaque score le logarithme de la part de sa classe. Ici, la classe « normal » ne pèse que 0,013 % de l'entraînement : le coup de pouce est énorme. Toutes les lignes normales sont retrouvées, mais des milliers d'attaques passent pour du trafic normal.
- En UNSW-NB15, le même geste aidait, parce que le test y est moins déséquilibré que l'entraînement (55 % d'attaques contre 68 %). Ici, le test a le même déséquilibre que l'entraînement : il n'y a aucun biais à corriger.
- Ce que la correction après coup optimise, c'est le **rappel macro** (il monte à 99,8 %), pas le F1 macro. Le choix de la mesure décide de ce qui compte comme « mieux ».
- Même chose en multiclasse : la pondérée et l'ajustée font passer le rappel des vols de données de 71 à 75 % (CE) à 83 à 94 %, mais leur précision sur cette classe tombe de presque 100 % à 2 à 30 %.

**Comparaison avec l'article : impossible en binaire.** Notre exactitude est de 99,99 % pour toutes les variantes, ce qu'un modèle qui répondrait toujours « attaque » obtiendrait aussi. L'article donne 75 à 89 %. Il n'a donc pas utilisé les mêmes données (son total de 3 119 345 lignes ne correspond ni à la version 5 % ni à la version complète). En multiclasse, notre exactitude (97 %) est un peu en dessous de la sienne (98 à 99,8 %).

**Temps de calcul.** 56,8 minutes de GPU pour les 54 entraînements, jusqu'à 80 s pour un entraînement de dnn3.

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
- **Un type jamais vu est détecté environ deux fois moins bien qu'un type vu**, quelle que soit la fonction de coût.
- **Même les R2L vus sont mal détectés** (13 % avec la CE). Hypothèse, non testée ici : les R2L du test ressemblent peu à ceux de l'entraînement, même à type égal.
- **Ces deux causes pèsent autant l'une que l'autre.** Avec la CE en binaire, sur environ 4 360 attaques ratées, environ 2 250 sont d'un type jamais vu et environ 1 870 sont des R2L d'un type vu. Ensemble, elles expliquent l'écart entre la validation (99,7 % de F1 macro en binaire) et le test (78,5 %).
- **La Focal Loss ne fait pas mieux que la CE**, ni sur les vus, ni sur les jamais vus.
- **La correction après coup fait le plus de bien**, surtout aux classes rares (R2L, U2R). Elle ne coûte aucun entraînement, mais elle augmente les fausses alertes et fait baisser le F1 macro multiclasse d'environ 4 points (56,2 contre 60,3 pour dnn3) : on choisit un autre point de fonctionnement, on ne fabrique pas un meilleur modèle.

## 6. Contrôle de reproductibilité

Le réseau dnn3, avec les mêmes graines, redonne exactement les F1 macro de l'expérience du 18/12 (18 cas sur 18, sur les trois jeux, au dixième de point). Le code de la grille et celui du 18/12 calculent donc la même chose.

## 7. Limites et ce qui reste

- **Bot-IoT est fait sans les CNN.** Ils sont trop lents sur ses 2,3 millions de lignes d'entraînement (après mise de côté de 20 % pour la validation) : la grille complète aurait dépassé la limite de 12 h d'une session Kaggle.
- **Bot-IoT n'a que 95 lignes normales et 16 vols de données dans le test.** Une ligne de plus ou de moins bouge le F1 macro de façon visible. Le jeu complet (plus de 70 millions de lignes) aurait plus de lignes rares, mais il est beaucoup plus lourd.
- **Nous n'utilisons pas les fichiers d'entraînement et de test officiels de Bot-IoT**, absents des copies Kaggle consultées. Notre découpage stratifié 80 / 20 a les mêmes tailles (2 934 817 / 733 705) et les mêmes parts de classes que l'officiel, qui est lui aussi un tirage stratifié 80 / 20.
- **Coût réel en GPU : 10 h 39**, mesuré dans les journaux Kaggle, au lieu des 5 h fixées au départ (NSL-KDD 2 h 57, UNSW-NB15 6 h 41, attaques jamais vues 3 minutes, Bot-IoT 57 minutes). L'estimation s'est trompée sur les CNN, 10 à 45 fois plus lents que les DNN. Le quota GPU gratuit de Kaggle est d'environ 30 h par semaine.
- **La correction après coup utilise les parts de classes de l'entraînement.** Elle aide en UNSW-NB15 binaire parce qu'elle va dans le bon sens (vers une répartition plus équilibrée), pas parce qu'elle connaît le test. Quand le test a le même déséquilibre que l'entraînement, elle fait du tort : c'est ce que montre Bot-IoT (section 4.4).
- **Trois graines** suffisent à voir qu'un écart est dans le bruit. Elles ne suffisent pas à mesurer un petit écart réel (moins d'un point).
- **Écart avec l'article sur les CNN** : non expliqué, faute de détails dans l'article.

## 8. Où se positionner

Ce qui a de la valeur, d'après nos résultats :
1. **Mesurer le hasard avant de conclure.** L'article compare des écarts de 1 à 3 points sur une exécution. Nos graines varient d'autant. C'est la critique la plus solide qu'on peut faire.
2. **Le déséquilibre se traite mieux par le choix du point de fonctionnement que par γ.** Le seul gain net de la Focal Loss (UNSW-NB15 binaire) vient de son α, qui déplace le seuil de décision ; γ n'y ajoute rien (essai témoin). La correction après coup (Menon et al., 2021) obtient presque le même effet sans réentraîner, et elle aide les classes rares de NSL-KDD plus que la Focal Loss. Mais ce déplacement n'est utile que si le test est moins déséquilibré que l'entraînement : sur Bot-IoT, il fait rater des milliers d'attaques. La bonne question n'est donc pas « quelle fonction de coût », mais « quelle répartition attend-on en vrai, et quelle erreur coûte le plus cher ».
3. **Sur NSL-KDD, la moitié des attaques ratées sont d'un type jamais vu.** Aucune fonction de coût ne règle cette part-là. C'est un pont naturel vers le travail du camarade sur les arbres de décision, qui trouve le même phénomène.
4. **Un réseau plus gros ou convolutif sert peu ici.** Le plus simple fait presque aussi bien, beaucoup plus vite. Le seul gain (1,5 point sur UNSW-NB15 binaire) ne justifie pas un calcul 40 fois plus long.

## 9. Fichiers

| Fichier | Contenu |
|---|---|
| `notebooks/architectures.py` | Le code (grille et mode « attaques jamais vues »). |
| `kaggle/<jeu>-architectures/`, `kaggle/botiot-architectures-dnn/`, `kaggle/nslkdd-nouveaute/` | Les notebooks envoyés sur Kaggle. |
| `resultats/architectures/<jeu>/` | Résultats bruts : `resultats.csv`, `par_classe.csv`, `matrices.json`, `historiques.json`. |
| `resultats/nouveaute/nslkdd/nouveaute.csv` | Détection par famille, types vus et jamais vus. |
| `resultats/temoin_alpha/unsw/` | Essai témoin α sans γ (carte graphique locale). |
| `resultats/ARCHITECTURES.md` | Tous les tableaux agrégés. |
| `resultats/article_exactitude.csv` | Tableaux 6 et 7 de l'article. |
| `outils/agreger_architectures.py` | Le script qui produit `ARCHITECTURES.md`. |
