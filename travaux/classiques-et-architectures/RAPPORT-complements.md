# Rapport : réseau de neurones (CE, CE pondérée, Focal Loss) et réglage de C

Projet scientifique S7, groupe 40. Compléments aux tests classiques, lancés et analysés le 18/12/2026.
Tous les chiffres : `resultats/COMPLEMENTS.md`. Courbes : `resultats/figures/courbes_apprentissage.png`.
Rapport précédent (modèles classiques) : `RAPPORT-tests-classiques.md`.

## 1. En bref

1. **γ seul ne change presque rien.** La Focal Loss réglée comme dans l'article (γ = 2, α = 0,25) fait jeu égal avec la CE simple sur 5 cas sur 6 : écart de 0,3 à 0,9 point de F1 macro, plus petit que l'écart entre graines. La seule exception nette est UNSW-NB15 en binaire : +3,7 points, et les trois graines de la Focal Loss battent les trois graines de la CE.
2. **Le rééquilibrage des classes pèse bien plus que γ**, mais il déplace les erreurs comme chez les modèles classiques. Il remonte les classes rares, par exemple U2R de 27 à 52 % de rappel sur NSL-KDD. Il fait aussi baisser le F1 macro dans 5 cas sur 6.
3. **Une seule exécution ne suffit pas pour trancher.** D'une graine à l'autre, le F1 macro du réseau varie jusqu'à 4,7 points. L'article compare la Focal Loss et la CE sur une exécution chacune, avec des écarts de 2 à 5 points : une partie peut venir du hasard.
4. **Le réseau bat nettement les modèles linéaires sur UNSW-NB15 et Bot-IoT.** En multiclasse sur Bot-IoT : 92,8 de F1 macro contre 50,2 pour le meilleur LinearSVC (51,2 une fois C réglé). Sur NSL-KDD, l'écart est faible.
5. **Pas de surapprentissage marqué.** Les courbes d'entraînement et de validation restent proches, et l'arrêt anticipé coupe à temps. Sur NSL-KDD, l'écart entre validation (95 % de F1 macro) et test (60 %) vient des attaques nouvelles du test, pas d'un apprentissage par cœur.
6. **Le réglage de C ne change pas les conclusions des modèles linéaires** : de −0,6 à +0,9 point de F1 macro sur le test (section 5).

## 2. Ce qui a été fait

### 2.1 Le plan 2 × 2

La Focal Loss contient deux ingrédients. Dans l'article, α vaut 0,25 : en binaire, 0,25 pour les attaques et 0,75 pour le trafic normal ; en multiclasse, le même nombre pour toutes les classes. Ce α ne rééquilibre pas les classes selon leur taille. On sépare donc les deux ingrédients :

| | γ = 0 | γ = 2 |
|---|---|---|
| poids de l'article | `ce` (CE simple) | `focale` (Focal Loss de l'article) |
| classes rééquilibrées (a_c = N / (K · N_c)) | `ce_ponderee` | `focale_ponderee` |

Tout le reste est identique d'une case à l'autre :
- le réseau : le DNN de l'article (512, 256 et 128 neurones, ReLU, dropout de 1 %) ;
- l'optimiseur : Adam, taux 10⁻³, lots de 1 024 (4 096 pour Bot-IoT) ;
- les données : 80 % de l'entraînement pour apprendre, 20 % pour la validation, découpage et prétraitement identiques à ceux des modèles classiques ;
- l'arrêt : jusqu'à 100 epochs, arrêt anticipé après 10 epochs sans progrès du F1 macro de validation ;
- la répétition : 3 graines par case.

Total : 3 jeux × 2 tâches × 4 fonctions de coût × 3 graines = **72 entraînements**, sur GPU T4 (Kaggle). Ils ont pris 1,2 h de GPU en tout. Aucun n'a atteint le plafond de 100 epochs.

### 2.2 Ce qui est écrit à la main

- **La fonction de coût J(w, b)**, sous ses quatre formes, d'après la formule de l'article :
  J = Σ a_y (1 − p_t)^γ (− log p_t) / Σ a_y.
- **L'optimiseur Adam** : moyennes glissantes du gradient et de son carré, corrections de départ, mise à jour.

Les deux sont vérifiés contre PyTorch au début de chaque notebook :
- la CE et la CE pondérée retombent exactement sur les fonctions de PyTorch ;
- la Focal Loss est vérifiée sur un cas calculé à la main ;
- Adam suit celui de PyTorch à 8 × 10⁻¹⁵ près en double précision.

Seuls les gradients sont calculés par PyTorch (dérivation automatique). Détails et explications : `notebooks/reseau.py`, sections B à D.

## 3. Résultats

F1 macro moyen sur 3 graines (± écart type), en %. La ligne « repère » est le meilleur LinearSVC de la grille.

| Jeu, tâche | ce | ce_ponderee | focale | focale_ponderee | Repère LinearSVC |
|---|---|---|---|---|---|
| NSL-KDD, binaire | **78,9** ± 0,8 | 77,4 ± 1,9 | 78,5 ± 1,0 | 77,8 ± 0,8 | 75,3 |
| NSL-KDD, multiclasse | **60,3** ± 1,2 | 57,8 ± 2,5 | 59,9 ± 2,4 | 58,9 ± 3,9 | 59,7 |
| UNSW-NB15, binaire | 85,8 ± 0,3 | 87,4 ± 0,7 | **89,5** ± 1,0 | 87,9 ± 1,2 | 82,5 |
| UNSW-NB15, multiclasse | **45,8** ± 0,8 | 42,3 ± 0,6 | 45,5 ± 1,6 | 42,7 ± 0,9 | 40,0 |
| Bot-IoT, binaire | **93,9** ± 0,5 | 75,9 ± 2,1 | 93,4 ± 1,3 | 70,9 ± 4,0 | 86,7 |
| Bot-IoT, multiclasse | **92,8** ± 1,3 | 77,0 ± 1,9 | 91,9 ± 1,2 | 71,7 ± 4,7 | 50,2 |

### 3.1 L'effet de γ

Écart focale − ce, sans rééquilibrage : −0,4, −0,4, **+3,7**, −0,3, −0,5, −0,9 points (dans l'ordre du tableau).
- Sauf UNSW-NB15 binaire, l'écart est plus petit que l'écart type entre graines : on ne peut pas dire que γ aide.
- Sur UNSW-NB15 binaire, le gain est réel. Les trois graines de la Focal Loss (88,3 ; 90,2 ; 90,0) dépassent les trois de la CE (85,7 ; 85,5 ; 86,1). Il vient d'un déplacement d'erreurs : fausses alertes de 27,1 à 15,8 %, détection de 97,4 à 94,2 %.
- **L'exactitude, la mesure principale de l'article**, ne sépare pas non plus la Focal Loss de la CE : écarts de 0 à 3,3 points, presque tous dans le bruit des graines.

### 3.2 L'effet du rééquilibrage

- **Il remonte les classes rares.** Sur NSL-KDD multiclasse, U2R passe de 27,4 à 51,7 % de rappel et R2L de 8,7 à 15,4 %. Sur UNSW-NB15 multiclasse, Worms passe de 14,4 à 81,1 %, Backdoor de 6,4 à 43,9 % et Analysis de 0,8 à 20,0 %.
- **Il fait reculer les grandes classes et baisse le F1 macro** : sur UNSW-NB15 multiclasse, Exploits passe de 87,9 à 49,6 % de rappel et les fausses alertes de 23,3 à 41,2 %.
- **Sur Bot-IoT, où la classe rare est le trafic normal (95 flux au test)** :
  - la CE simple reconnaît en moyenne 88 normaux sur 95 et laisse passer 17 attaques ;
  - la CE pondérée en reconnaît 94, mais laisse passer 176 attaques ;
  - la précision de la classe « normal » s'effondre, d'où la chute du F1 macro (93,9 → 75,9).

  C'est le même échange que chez LinearSVC, en dix fois moins grave : LinearSVC pondéré laissait passer 2 514 attaques.
- **Il rend l'apprentissage instable sur Bot-IoT.** Les poids atteignent près de 4 000 pour la classe normale. La perte oscille fortement (figure, en bas à droite) et l'écart entre graines monte à 4,7 points.

### 3.3 Le réseau face aux modèles linéaires

- Avec sa meilleure fonction de coût, le réseau fait mieux que le meilleur LinearSVC dans les six cas, nettement sur Bot-IoT (+42,6 points en multiclasse) et sur UNSW-NB15 (+7 points en binaire, +5,8 en multiclasse).
- Sur NSL-KDD multiclasse, l'écart n'est que de 0,6 point : la difficulté de ce jeu vient surtout des attaques nouvelles du test, qu'aucun modèle n'a vues.
- Les rappels des classes rares restent pourtant comparables. Sur NSL-KDD, U2R est retrouvé à 50,7 % par LinearSVC avec SMOTE et à 51,7 % par le réseau avec CE pondérée.

### 3.4 Surapprentissage

La figure trace, epoch par epoch, la CE simple sur l'entraînement et sur la validation (multiclasse, graine 0).
- **NSL-KDD et Bot-IoT avec la CE simple** : les deux courbes se superposent, pas de surapprentissage.
- **UNSW-NB15 avec la CE simple** : l'écart se creuse lentement après l'epoch 40 environ. La validation plafonne pendant que l'entraînement continue de baisser : c'est un début de surapprentissage, contenu par l'arrêt anticipé.
- **Validation et test peuvent diverger sans surapprentissage.** Sur NSL-KDD, le F1 macro de validation atteint 95 % et celui du test 60 %. La validation est tirée du même fichier que l'entraînement, alors que le test contient des attaques jamais vues. Une bonne validation ne garantit donc pas un bon test quand le test change de nature.

## 4. Ce que ça apporte à la lecture de l'article

1. **La comparaison qui manquait, CE pondérée contre Focal Loss, est faite.** Sur nos données, γ n'apporte presque rien de mesurable, et le rééquilibrage agit beaucoup plus. Mais il échange des erreurs au lieu d'en supprimer, et le choix entre les variantes dépend du coût de chaque erreur.
2. **Les gains annoncés par l'article (2 à 5 points d'exactitude) sont de l'ordre de la variation entre graines que nous mesurons** (jusqu'à 2,4 points d'exactitude, 4,7 points de F1 macro). Sans répétitions, ils ne permettent pas de conclure.
3. **Le rappel par classe montre ce que les moyennes cachent** : la même fonction de coût peut gagner sur U2R et perdre sur Exploits.

Limites :
- un seul réseau (le DNN de l'article), sans le CNN ;
- des réglages simplifiés (lots plus grands, taux fixe, 100 epochs au plus) ;
- γ = 2 seulement ;
- Bot-IoT dans une version différente de celle de l'article (3,67 millions de lignes contre 3,12) ;
- 3 graines, assez pour voir le bruit, trop peu pour un test statistique serré.

## 5. Réglage de C (LinearSVC)

Question : les modèles linéaires étaient-ils mal réglés ? C (la force de la régularisation) a été choisi parmi 0,001, 0,01, 0,1, 1 et 10 sur la validation, puis le modèle retenu a été mesuré une seule fois sur le test. Fait sur les trois jeux, binaire et multiclasse, pour les trois variantes (18 cas au total).

**Réponse : non, le réglage par défaut (C = 1) n'était pas en cause.**
- La validation retient C = 10 ou C = 1 dans 17 cas sur 18 : entre ces deux valeurs, le F1 de validation bouge de 1 point au plus.
- Sur le test, le F1 macro bouge de −0,6 à +0,9 point par rapport à C = 1, et de 0,2 point au plus dans 16 cas sur 18.
- Le seul gain notable : Bot-IoT multiclasse pondéré, C = 0,01, de 50,2 à 51,2 de F1 macro. Le réseau reste loin devant (92,8).

Les conclusions des tests classiques tiennent donc, et l'écart avec le réseau ne vient pas d'un mauvais réglage du modèle linéaire.

Deux remarques pour l'oral :
- **La validation annonce mieux que le test quand le test est différent.** NSL-KDD multiclasse standard : 87,8 % en validation, 55,5 % sur le test. UNSW-NB15 binaire : 92,4 % contre 79,8 %. Les deux tests contiennent des attaques ou des répartitions absentes de l'entraînement. Sur Bot-IoT, où le test est tiré au hasard dans les mêmes données, validation et test concordent à 3 points près.
- **Convergence** : 3 entraînements finaux sur 30 (un par jeu) et 4 entraînements de validation sur 90 ont atteint la limite de 5 000 itérations. Leurs scores restent dans la ligne des valeurs de C voisines.

## Fichiers

| Quoi | Où |
|---|---|
| Tableaux complets | `resultats/COMPLEMENTS.md` |
| Courbes d'apprentissage | `resultats/figures/courbes_apprentissage.png` (script : `outils/figure_courbes.py`) |
| Résultats bruts du réseau | `resultats/reseau/<jeu>/` : `resultats.csv`, `par_classe.csv`, `matrices.json`, `historiques.json` (courbes de chaque entraînement), `kaggle.log` |
| Résultats bruts du réglage de C | `resultats/reglage_c/<jeu>/` : `validation.csv` (F1 de validation pour chaque C), `resultats.csv` |
| Notebooks sources | `notebooks/reseau.py`, `notebooks/tests_classiques.py` (mode `reglage_c`), `notebooks/commun.py` |
