# Déséquilibre en classification tabulaire — littérature large

## Benchmarks et synthèses

- **CLIMB** (NeurIPS 2025, arXiv 2505.17451) — LE benchmark actuel :
  73 datasets, IR>2, 29 méthodes CIL, package `imbalanced-ensemble`
  (github.com/ZhiningLiu1998/imbalanced-ensemble). Métriques : AUPRC,
  macro-F1, balanced accuracy.
- **"Do we need rebalancing strategies?"** (arXiv 2402.03819) — SMOTE et
  variantes : bénéfices faibles/inconstants sur tabulaire ; Focal ≈ NE.
- **"How to Train Under Class Imbalance"** (NeurIPS 2023) — recette MLP
  complète pour tabulaire imbalancé : SAM-A, label smoothing, SGD cosine,
  petits batchs → bat les GBDT sur Otto/Covertype/Adult.

## Familles de méthodes (ordre de preuve sur tabulaire)

1. **Pondération de classes (WCE)** — simple, constante, déjà notre meilleur
   résultat (+5.5 pts multiclass). `pos_weight`/`class_weight`.
2. **Logit adjustment** (Menon et al. 2021) — `logit_y -= τ·log π_y` à
   l'inférence ou loss ajustée ; corrige le biais de fréquence, ~gratuit.
   Bon en long-tail, à tester chez nous (post-traitement, pas d'entraînement).
3. **ASL — Asymmetric Loss** (Ridnik ICCV 2021) — γ différent pos/nég +
   marge ; conçu pour labels bruités. Testé sur GBDT avec gains.
   **NIDS = labels bruités par nature** → candidat fort.
4. **Ensembles** — CLIMB montre que ça marche ; notre GBDT + DNN + CNN
   en vote/soft-voting est une piste peu coûteuse.
5. **Resampling (SMOTE/cleaning)** — mitigé : aide parfois, dégrade souvent
   (CLIMB). SMOTE est déjà une baseline citée par le papier.
6. **LDAM / EQL / margin losses** — long-tail vision, résultats mixtes en
   tabulaire (benchmark SMOTE-paper : LDAM < NE).

## Techniques kaggle-tabulaire confirmées (transposables)

- **Class-balanced sample weights** = gain direct quand la métrique est
  balanced/F1 (writeup Playground S6E7 : +0.07 OOF LightGBM)
- **Isotonic calibration** post-train (Financial Stress winner)
- **OOF + early stopping sur logloss**, probabilities clip [1e-6, 1-1e-6]
- **Ne pas optimiser le LB** : choisir par CV/OOF (règle des comps récentes)

## Hypothèse de travail pour la suite

Le papier a raison sur un point : le **déséquilibre doit être traité**.
Mais le bon outil n'est pas focal loss — c'est la combinaison
**WCE/ASL + logit adjustment + éventuellement un classifieur plus cost-sensitive
(GBDT pondéré)**. Le prochain papier à reproduire devrait être un de ceux
ci-dessus (ASL ou logit-adjusted CE sont les plus implémentables from scratch).
