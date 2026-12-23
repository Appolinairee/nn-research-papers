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
