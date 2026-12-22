# Focal loss — littérature et verdicts

## Papier source

- **Lin et al., Focal Loss for Dense Object Detection** (ICCV 2017)
  - `FL(p_t) = -α_t (1-p_t)^γ log(p_t)`, γ=2, α=0.25 pour détection d'objets
  - Contexte d'origine : déséquilibre **extrême** (~1:1000 foreground/background)
  - α=0.25 y **dévalue la classe rare** — contre-intuitif mais ça marche dans ce
    régime car `(1-p_t)^γ` fait déjà le gros du travail

## Papier reproduit (notre sujet)

- **Mulyanto et al., FL-NIDS**, Symmetry 2021, 13, 4 — doi:10.3390/sym13010004
  - Code : `github.com/Mulyanto/FL-NIDS` — **vide**, jamais publié
  - Baselines CE/SMOTE : résultats **cités** des refs [4],[6],[21], pas re-exécutés
  - Protocole : pas de preprocessing, split, seeds ni variante de F1 documentés
  - Suite : *Using Optimized Focal Loss for Imbalanced Dataset on NIDS*,
    IEEE VTC 2022-Spring (doi:10.1109/vtc2022-spring54318.2022.9861034) —
    les mêmes auteurs ont cherché les meilleurs hyperparamètres FL ;
    utilise **UNSW-NB15 uniquement**

## Variantes et concurrentes (pertes pour tabulaire/déséquilibre)

| Perte | Référence | Idée | Pertinence pour nous |
|---|---|---|---|
| Weighted CE | standard | poids par classe `w_c` | **déjà testé : +5.5 pts, meilleur levier** |
| Class-balanced loss | Cui et al. 2019 | poids ∝ 1/fréquence effective | à tester, proche de WCE |
| **LDAM** | Cao et al. NeurIPS 2019 | marge additive pour classes rares | performant en long-tail vision ; souvent faible en tabulaire |
| **Logit adjustment** | Menon et al. 2021 | ajustement des logits par log π_y | post-hoc, simple à implémenter, bon en long-tail |
| **ASL** (Asymmetric Loss) | Ridnik et al. ICCV 2021, arXiv 2009.14119 | γ⁺≠γ⁻ + **probability shifting** (m=0.05) | **candidat fort** :Labels bruités NIDS ; config standard γ⁺=0, γ⁻=4, m=0.05, Adam 60 epochs |
| **DeepIDEA attack-sharing loss** | Zhang et al. IEEE DataCom 2019, arXiv 2103.09713 | pénalité asymétrique : rate attack→benign >> attack→attack | **spécifique NIDS**, CBA meilleur sur KDD99/CICIDS17/18 ; λ=10 |
| CE-FL-NIDS (two-stage) | Luo et al. ICFTIC 2021 | CE pré-entraînement puis FL fine-tune | +6.37 pts F1 vs CE-CE sur UNSW-NB15 multiclass |
| CBF-IDS | Appl. Sci. 2023, mdpi 2076-3417/13/21/11629 | CNN-BiLSTM + focal | focal dans un pipeline plus riche, pas isolé |
| CSCVAE-NID | Entropy 2025, mdpi 1099-4300/27/11/1086 | CVAE data-aug + cost-sensitive matrix | CICIDS2017/UNSW, 2 étages données+algo |
| **LANMAN 2026 comparative eval** | Kanamori et al., doi:10.1109/lanman69841.2026.11623485 | comparaison losses imbalance-mitigation sur MLP 2 couches, trafic réseau | **le plus proche de notre setup** — résultats à récupérer (IEEE, peut-être paywall) |
| **EQL / EQL-v2** | Tan et al. CVPR 2020/2021 | reweight par gradient accumulé | vision longue traîne ; adaptable au binaire |
| **Equalized Focal (EFL)** | Li et al. CVPR 2022 | γ par catégorie | focal corrigé, restreint vision |
| Seesaw / GCL / EAT | divers 2021-2023 | compensation inter-classe | complexe, vision surtout |

## Verdicts benchmarks (important pour nous)

1. **"Do we need rebalancing strategies?"** (arXiv 2402.03819, 2024)
   - Sur tabulaire binaire : **Focal loss ≈ NE (no rebalancing)** ; LDAM pire.
   - Conclusion des auteurs : ces méthodes "ne semblent pas prometteuses pour la
     classification binaire sur données tabulaires". → confirme nos résultats.

2. **CLIMB — Class-imbalanced Learning Benchmark on Tabular Data**
   (NeurIPS 2025 D&B, arXiv 2505.17451, github.com/ZhiningLiu1998/imbalanced-ensemble)
   - 73 datasets réels, IR>2, 29 méthodes CIL unifiées
   - Takeaway 1 : **le rééquilibrage (sous/sur-échantillonnage, cost-sensitive)
     dégrade souvent** ; le *cleaning* est plus sûr
   - Takeaway 2 : les **ensembles** sont efficaces ; AUPRC + macro-F1 + balanced acc
     comme métriques (pas accuracy)

3. **"Improving GBDT performance on imbalanced datasets"** (Neurocomputing 2025,
   arXiv 2407.14381)
   - WCE, FL, ASL, AWE, ACE sur LightGBM/XGBoost/CatBoost, 40 datasets
   - **WCE = gains les plus constants** ; FL aide parfois, dégrade parfois
     (2 datasets en baisse) ; ASL bon sur labels bruités

4. **"How to Train Under Class Imbalance"** (NeurIPS 2023)
   - Sur tabulaire : MLP tuné (SAM-A, label smoothing, SGD+cosine, petit batch)
     **bat XGBoost et FT-Transformer** — le problème n'est pas que "GBDT gagne",
     c'est que nos MLP ne sont pas tunés (Adam fixe, pas de scheduler)

5. **"Focal Loss Fails at Extreme Imbalance"** (Research Square 2026)
   - IR>50 : focal loss **effondre l'entraînement** ; marche seulement IR<5.
   - NSL-KDD IR ~2 → zone où focal est neutre : cohérent avec nos mesures.

## Détail des candidates (approfondi)

### ASL — Asymmetric Loss (Ridnik et al., ICCV 2021)
- `L+ = (1-p)^γ+ log p`, `L- = p^γ- log(1-p)` — γ découplés
- Config standard : **γ+ = 0** (positifs non atténués !), γ- = 4, margin shift m = 0.05
- Le shift `m` : les négatifs avec p < m sont complètement ignorés (hard threshold)
- Différence clé vs focal : focal atténue les positifs aussi (via α et γ commun) ;
  ASL **protège les positifs** et ne coupe que les négatifs sûrs
- Adaptation binaire NIDS : positives = attacks (minorité) → γ+=0 évite de les
  diluer, γ-=4 nettoie les négatifs faciles, m ignore les quasi-certitudes

### Logit adjustment (Menon et al., ICLR 2021, arXiv 2007.07314)
- `argmax_y f_y(x) - τ·log π_y` — correction bayésienne du prior de classe
- Deux modes : **post-hoc** (ajuster les logits à l'inférence, τ balayé sur val)
  ou **in-loss** (balanced softmax)
- Avantage : ne change pas l'entraînement, corrige le biais de fréquence
- τ=1 = correction complète du prior ; τ<1 = partiel

### DeepIDEA attack-sharing loss (Zhang et al., IEEE DataCom 2019)
- Perte asymétrique par type d'erreur : attack→benign (raté = le pire) >>
  attack-attack (confusion entre classes d'attaque, moins grave)
- `J_AS = J_CE - λ·Σ I(y=attack)·log(p_benign)` avec λ=10
- CBA (class-balanced accuracy) meilleur sur KDD99/CICIDS17/18 vs 8 SOTA
- **Spécifique intrusion** — une loss qui encode la sémantique du domaine

### LANMAN 2026 (à surveiller)
- "Comparative Evaluation of Loss Function-Based Imbalance Mitigation
  Methods for Intrusion Detection" — Kanamori, Park, Mubeen, Crum
- MLP 2 couches sur trafic réseau, compare les pertes d'imbalance-mitigation
- Probablement la comparaison la plus propre de notre problème — accès IEEE
  à vérifier (peut-être via browserpreview/campus)

## Lecture d'ensemble

- Le gain FL du papier est **contexte-visage** (détection d'objets, IR extrême)
  transposé à un régime où il est neutre ou nuisible.
- Sur tabulaire déséquilibré, les leviers prouvés sont : **pondération de
  classes (WCE)**, **logit adjustment**, **ASL**, **ensembles**, et
  **tuning sérieusement le MLP** (scheduler, label smoothing, SAM).
- Personne n'a reproduit publiquement un gain FL sur NSL-KDD/UNSW — le seul
  papier qui l'affirme est celui-ci, avec une comparaison inter-papiers.
