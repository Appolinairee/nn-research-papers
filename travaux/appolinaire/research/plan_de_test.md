# Plan de test — résolving the imbalance problem properly

Basé sur la recherche (`articles/`, `competitions/`) et nos résultats.
Ordonné par coût/bénéfice. "Coût" = temps GPU + complexité
d'implémentation from scratch.

## Piste A — Finir la validation FL-NIDS (en cours)

- [ ] **A1** `nids-dnn-lab-bin-cpu` (RUNNING) : DNN binaire avec protocole
      labo NTUST (KDDTest-21 + MinMax par split). Si F1 ~0.81-0.84 →
      preprocessing explique l'écart ; sinon chiffres du papier non
      reproductibles. *Coût : ~6-12h CPU, déjà lancé.*
- [ ] **A2** Si A1 concluant : même protocole en multiclass (kernel GPU
      quand quota reset). *Coût : ~6h GPU.*

## Piste B — Remplacer FL par des losses prouvées (recommandé)

Le papier a raison sur le problème (déséquilibre), tort sur l'outil (FL
ne marche pas en tabulaire). Les vraies candidates :

- [ ] **B1 — Logit adjustment** (post-traitement, ~1h) : nos classifieurs
      existants + `logit_y -= τ·log π_y` à l'inférence, τ balayé sur val.
      Zéro retraining. Attendu : +1-3 pts macro-F1 sur classes rares.
- [ ] **B2 — ASL** (Asymmetric Loss, ~2-3h) : config papier `γ+=0, γ-=4, m=0.05`.
      γ+=0 = positifs **jamais atténués** (vs focal qui les dilue via α_t) —
      c'est précisément le défaut de FL-NIDS. Shift m ignore les négatifs
      quasi-certains. From scratch : ~40 lignes + FD-check gradient.
- [ ] **B3 — DeepIDEA attack-sharing** (~2h, binaire seulement) : pénalité
      asymétrique attack→benign. Spécifique NIDS, λ=10. multiclass :
      version "attack-partagée" = tous les attacks partagent un pseudo-label.
- [ ] **B4 — Class-balanced focal** : FL avec `α_c = 1/freq_c` au lieu
      de 0.25 fixe — corrige le défaut du papier (α constant inadapté).
- [ ] **B5 — CE-FL two-stage** (Luo et al.) : pré-entraînement CE puis
      fine-tune FL — +6.37 pts F1 rapporté sur UNSW multiclass. Notre
      boucle supporte déjà 2 phases (rejouer avec warm start).
- [ ] **B6 — WCE optimisé** : balayer la forme du poids
      (`sqrt(n_max/n_c)` actuel vs `n_max/n_c` vs CB-loss `(1-β)/(1-β^n)`).
      Déjà notre meilleur levier — le pousser plus loin.

## Piste C — Architecture (si on veut un vrai gain)

- [ ] **C1 — MLP tuné** (NeurIPS 2023 "How to Train Under Class Imbalance") :
      SGD+cosine, label smoothing, petit batch, SAM-A — leur recette bat
      XGBoost sur tabulaire. Notre Adam fixe est sous-optimal.
- [ ] **C2 — FT-Transformer / ResNet tabulaire** : les archis qui
      gagnent les comps récentes. Plus lourd à implémenter from scratch.
- [ ] **C3 — CNN** : toujours pas abouti (timeouts). Si relancé :
      checkpt par seed + scope réduit (2 seeds, epochs 150).

## Piste D — Ensembling (facile, gains prouvés)

- [ ] **D1 — Soft-voting GBDT + DNN + CNN** : nos 3 modèles existent,
      moyennage des probabilités. CLIMB montre que les ensembles sont
      le levier le plus fiable en CIL tabulaire. ~1h de code.
- [ ] **D2 — Isotonic calibration** sur les probabilités (gain
      documenté sur Financial Stress : +0.02-0.04).

## Recommandation

**B1 + D1 d'abord** (quasi-gratuit, gains attendus), puis **B2** si on
veut un vrai papier à écrire ("ASL bat FL sur NIDS" serait un résultat
publishable — personne ne l'a fait proprement). A1 en cours donne le
verdict final sur FL-NIDS.
