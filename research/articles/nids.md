# NIDS — état de l'art et reproductibilité

## Datasets (rappel)

- **NSL-KDD** : KDDTrain+ (125 973) / KDDTest+ / KDDTest-21 (11 850, +attaques
  inconnues). 41 features, 3 catégoorielles (protocol_type, service, flag).
- **UNSW-NB15** : 2,5M flows bruts, train/test officiels 175k/82k, 49 features,
  10 classes. Versions nettoyées sur Kaggle.
- **Bot-IoT** : 3,1M flows, 5 labels, très déséquilibré.
- **CICIDS2017/2018** : alternative moderne, utilisée dans les benchmarks
  récents (algorithms 2025 comparison).

## Ce que la littérature récente obtient (à relativiser)

- **Attention-CNN-LSTM** (Nature Sci Rep 2025) : 94.8-97.5% accuracy sur
  NSL-KDD/Bot-IoT — mais accuracy ≠ macro-F1, protocole flou
- **xIDS-EnsembleGuard** (TrustCom 2024) : ensemble XGB+CatBoost+LSTM+GRU,
  meta-modèle → F1 ~0.97 par classe sur NSL-KDD (chiffres suspects, à vérifier)
- **Revue DL pour IDS** (Proc. Telecommunication Universities) : RNN à
  99.79% accuracy — même réserve
- **"Machine Learning for IDS: A Reproducible Baseline"** (SMIJ) + repo
  github.com/Salma-00 — insistent sur la reproductibilité
- **"Deterministic Comparison of Classical ML and Hybrid DL"** (Algorithms
  2025, mdpi.com/1999-4893/18/12/749) : LR/LDA + AE-embeddings, leakage-free,
  **package de réplication complet** — référence méthodologique à suivre ;
  F1 max ~0.7583 sur NSL-KDD avec SMOTE

## Enseignements pour nous

1. **Les scores publiés en NIDS sont systématiquement gonflés** : mauvaise
   gestion du test (KDDTest-21 avec attaques inconnues souvent ignoré),
   preprocessing non décrit, accuracy au lieu de macro-F1. Nos ~76-79 F1
   binaire sont dans la fourchette honnête.
2. **Les GBDT restent la baseline à battre** — nos résultats (78.7 F1
   binaire) sont cohérents avec la littérature récente.
3. **Personne ne publie de gain focal loss reproductible sur NIDS** —
   FL-NIDS est le seul, et il est méthodologiquement fragile.
4. Pour un article/papier suivant : les papiers **reproductibles**
   (package de réplication, seeds, splits documentés) sont rares —
   c'est justement ce qui rendrait notre travail publiable.
