# Protocole commun — brouillon (Appolinaire)

> À valider ensemble avant toute comparaison de chiffres entre travaux/.
> Ce document décrit **notre protocole actuel** (travaux/appolinaire) pour servir de base de discussion.

## Dataset : NSL-KDD

- Fichiers : `KDDTrain+` / `KDDTest+` (version standard)
- Variante alternative en cours : protocole labo NTUST (KDDTest-21, MinMax par split) — à décider si on l'adopte ou la documente seulement

## Prétraitement (notre version)

| Étape | Choix actuel |
|---|---|
| Features catégorielles (protocol_type, service, flag) | One-hot, catégories inconnues → colonne `<unknown>` |
| Features numériques | Z-score (moyenne/std fit sur train uniquement) |
| Split train/val | 80/20 stratifié sur les labels, seed fixe |
| Test | KDDTest+ officiel, jamais touché avant l'éval finale |
| Encodage labels | One-hot (multiclass) / binaire 0-1 |

## Entraînement

| Paramètre | Valeur |
|---|---|
| Seeds | 42, 43, 44 (3 runs par config, moyenne ± std) |
| Optimiseur | Adam, lr = 1e-4, decay = 0.004 |
| Batch | 64 |
| Epochs max | 250 |
| Early stopping | patience 25, **critère = macro-F1 de validation** (à confirmer) |
| Dropout DNN | 0.01 (Table 2 du papier) |
| Perte focal | γ = 2, α = 0.25 |

## Métriques

- **Macro-F1** (moyenne des F1 par classe) — métrique principale
- Micro-F1, précision/rappel par classe aussi rapportés
- ⚠️ Le papier ne précise pas quelle variante de F1 il rapporte — à trancher ensemble

## Points ouverts à décider ensemble

1. **Métrique principale** : macro-F1 partout ? Le papier rapporte peut-être du F1 par classe ou micro.
2. **Test set** : KDDTest+ (standard) ou KDDTest-21 (protocole labo NTUST) ?
3. **Normalisation** : z-score fit train (notre choix) vs MinMax fit par split (labo NTUST — fuite de distribution sur le test).
4. **Seeds** : 3 suffisent ? (moyenne ± std rapportée)
5. **Early stopping** : sur val loss ou val macro-F1 ?
6. **Encodage catégoriel** : garder `<unknown>` ou coller exactement au one-hot 84 dims du labo ?
7. **Périmètre** : NSL-KDD seul pour la comparaison croisée, ou UNSW-NB15 / BoT-IoT aussi ?

---

## Comparaison avec les autres travaux (ajout de Daniel, 23/12)

Relevé dans le code de chacun. La colonne d'Appolinaire reprend son brouillon ci-dessus. Une case vide veut dire « sans objet » ou « pas encore fait ».

### Données et découpage

| Point | Appolinaire | Mame Lesse | Daniel |
|---|---|---|---|
| Test NSL-KDD | KDDTest+ (KDDTest-21 en variante) | KDDTest+ | KDDTest+ |
| Test UNSW-NB15 | | partition officielle | partition officielle |
| Bot-IoT | en cours | prévu : tirage stratifié 70 / 30 | version 5 %, tirage stratifié 80 / 20 (graine 42) |
| Validation | 80 / 20 stratifié | 20 % de l'entraînement pour le balayage de profondeur ; arbres de base sans validation | 80 / 20 stratifié (graine 42) |

### Prétraitement

| Point | Appolinaire | Mame Lesse | Daniel |
|---|---|---|---|
| Variables catégorielles | one-hot + colonne `<unknown>` | encodage ordinal (inconnue → −1) | one-hot, modalités inconnues ignorées (ligne à zéro) |
| Variables numériques | z-score ajusté sur l'entraînement | aucune (inutile pour les arbres) | z-score ajusté sur l'entraînement |

### Entraînement des réseaux

| Paramètre | Appolinaire | Daniel |
|---|---|---|
| Réseau | 512, 256, 128 | 512, 256, 128, et aussi dnn1, dnn2, cnn1 à cnn3 |
| Optimiseur | Adam, lr = 1e-4, decay = 0.004 | Adam, lr = 1e-3 |
| Batch | 64 | 1 024 |
| Epochs max / patience | 250 / 25 | 100 / 10 |
| Critère d'arrêt | macro-F1 de validation (à confirmer) | macro-F1 de validation |
| Sortie binaire | sigmoïde + BCE | softmax à 2 sorties + CE |
| Focal Loss | γ = 2, α = 0,25 | γ = 2, α = 0,25 |
| Poids de la CE pondérée | `sqrt(n_max / n_c)` | `N / (K · N_c)` |
| Seeds | 42, 43, 44 | 0, 1, 2 |

Mame Lesse : 1 graine (42), modèles scikit-learn.

### Mesures

| | Appolinaire | Mame Lesse | Daniel |
|---|---|---|---|
| Principale | macro-F1 | macro-F1 | macro-F1 |
| En plus | micro-F1, précision et rappel par classe | exactitude, exactitude équilibrée, détection, fausses alertes | exactitude, rappel macro, détection, fausses alertes, rappel par classe |
| Écart « significatif » | moyenne ± écart type | | « séparés » : les 3 graines d'une variante toutes au-dessus des 3 de l'autre |

## Points ouverts en plus des 7 ci-dessus

8. **Taille du lot, taux d'apprentissage, patience** : nos deux chaînes DNN diffèrent surtout là (64 / 1e-4 / 25 contre 1 024 / 1e-3 / 10). C'est la piste la plus probable pour nos écarts de 3 à 5 points sur NSL-KDD (voir `SYNTHESE-EQUIPE.md`, § 4).
9. **Poids de la CE pondérée** : une forme commune, ou les deux comparées ?
10. **Découpage de Bot-IoT** : 70 / 30 ou 80 / 20, version 5 % ?
11. **Liste minimale de mesures** pour tous, et un critère commun pour dire qu'un écart dépasse le hasard des graines.

## Décisions proposées (Daniel, 01/01/2027) : à valider par le groupe avant la fusion

Règle de base : on ne compare deux résultats que s'ils ont été obtenus dans les mêmes conditions.

| # | Point | Proposition | Pourquoi |
|---|---|---|---|
| 1 | Mesure principale | **F1 macro et erreur équilibrée** (= 1 − rappel macro), toujours avec le **rappel de chaque classe** et le taux de fausses alertes | l'article de Menon vise l'erreur équilibrée ; le rappel par classe est ce que l'article 1 ne publie pas |
| 2 | Test NSL-KDD | **KDDTest+** ; KDDTest-21 en complément pour les attaques inconnues | standard, comparable à la littérature |
| 3 | Normalisation | **z-score ajusté sur l'entraînement seul** | ajuster sur le test est une fuite d'information |
| 4 | Graines | **42, 43, 44** ; moyenne ± écart type | la variation entre graines atteint 4,7 points |
| 5 | Arrêt anticipé | sur le **F1 macro de validation** | déjà utilisé par deux chaînes |
| 6 | Catégorie inconnue | colonne `<unknown>` | effet faible, à documenter |
| 7 | Périmètre | les **3 jeux en binaire** ; NSL-KDD et UNSW-NB15 en multiclasse | conclusions sur plusieurs régimes de déséquilibre |
| 8 | Lot, taux, patience | **64, 1e-4, 25** (article et Appolinaire) ; 1 024, 1e-3, 10 = variante rapide signalée | cause probable des 3 à 5 points d'écart entre nos chaînes |
| 9 | Poids de la CE pondérée | **N / (K · N_c)** (inverse de la fréquence) | forme rendue cohérente par le théorème 1 de Menon |
| 10 | Bot-IoT | version d'Appolinaire (300 000 lignes, tirage stratifié), à documenter | la plus utilisée |
| 11 | Écart significatif | **« séparés »** : les 3 graines de l'une toutes au-dessus des 3 de l'autre | éviter de prendre du hasard pour un progrès |
| 12 | Sorties sauvegardées | **logits de validation et de test** pour chaque entraînement | permet de tester l'ajustement des logits et la calibration sans réentraîner |

| Date | Point | Décision |
|---|---|---|
| | | |
