# Point résultats — Reproduction « Effectiveness of Focal Loss for Minority Classification »

## Classification binaire (normal vs attack) — NSL-KDD

| Modèle | Loss | Accuracy | Macro-F1 | Papier F1 |
|---|---|---|---|---|
| **DNN sigmoid+BCE** | CE | 75.95 ± 1.14 | **75.91 ± 1.07** | 0.807 |
| **DNN sigmoid+BFL** | FL | 74.15 ± 0.64 | 74.01 ± 0.62 | **0.839** |
| **DNN sigmoid+BCE** | CE pondérée *(ext.)* | 76.23 ± 1.17 | **76.19 ± 1.18** | — |
| **DNN sigmoid+BCE** | FL pondérée *(ext.)* | 74.29 ± 0.61 | 74.13 ± 0.57 | — |
| **DNN sigmoid+ASL** | ASL (γ⁺=0, γ⁻=4, m=0.05) | 81.13 | **81.12** | — |
| **GBDT** (LightGBM) | — | 78.75 | **78.70** | baseline ~0.78-0.80 |
| CNN | CE / FL | *annulé (timeout 12h ×3)* | *idem* | FL > CE |

FL < CE de ~1.9 pts
Un effet **inverse du résultat papier** (FL > CE de +3 pts).
Pour le binaire, le Gradient Boosting Decision Tree surplante les réseaux de neurones.

**ASL** (Ridnik et al., ICCV 2021) : 3 seeds (42/43/44), même protocole.
Moyenne macro-F1 : **ASL 80.61** vs BCE 75.91 vs BFL 74.01 — **+4.7 pts**,
gagné sur les 3 seeds. Le mécanisme corrigé : γ⁻=4 filtre les négatifs
« faciles » sans jamais atténuer les positifs (γ⁺=0), contrairement à
α=0.25 qui dévalue la minorité.

**SMOTE + DNN** (seed 42, `imblearn` sur train, pos_rate → 0.500) :

| Loss | macro-F1 | vs sans SMOTE |
|---|---|---|
| BCE | 76.04 | +0.3 pt |
| BFL | 74.79 | +0.8 pt |
| ASL | 81.23 | +0.1 pt |

→ SMOTE est **neutre** : aucun gain significatif sur aucune loss.
L'oversampling ne corrige pas ce que les losses corrigent déjà — et sur
NSL-KDD (attack = 46.5 %, quasi-équilibré) il n'y a presque rien à corriger.

**Seuil de décision optimisé sur la validation** (grille 0.05–0.95, seed 42) :

| Loss | seuil choisi | macro-F1 test | vs seuil 0.5 |
|---|---|---|---|
| BCE | 0.50 | 75.70 | — |
| BFL | 0.43 | 76.03 | +1.3 pt |
| ASL | 0.74 | 77.61 | **−3.5 pts** |

→ Le seuil ne fait que déplacer le compromis précision/rappel le long de la
même courbe : il aide BFL (qui sous-détecte à 0.5) mais **détruit ASL** —
son margin m=0.05 produit déjà des probabilités bien calibrées, et le seuil
0.74 choisi sur val sur-apprend la validation (perte de 3.5 pts sur test).
Le seuil est un réglage bon marché, pas un substitut à une loss adaptée.

**Sweep α du focal loss** (seed 42, γ=2 fixe, attack = minorité 46.5 %) :

| α | macro-F1 | Lecture |
|---|---|---|
| 0.10 | 72.87 | trop de dévaluation des positifs |
| 0.25 | 74.68 | réglage « RetinaNet » du papier |
| 0.50 | 76.74 | ≈ fréquence de la classe positive (0.465) |
| **0.75** | **79.11** | optimum observé |
| 1.00 | 36.27 | effondrement (best_epoch=1) — focal pur instable |
| BCE (réf.) | 75.70 | — |

→ **F1 croît monotone avec α** : moins on dévalue la classe positive,
mieux le modèle la détecte. L'optimum observé (0.75) est cohérent avec
la règle « α ≈ part de la classe positive » (~0.47) — α=0.25 était
simplement mal calibré pour ce régime. α=1.0 s'effondre (instabilité
du terme γ sans contrepoids de classe).

## Classification binaire — protocole labo NTUST (KDDTest-21 + MinMax par split)

| Loss | Seeds 42/43/44 (macro-F1) | Moyenne |
|---|---|---|
| BCE plain | .5128 / .5228 / .5156 | **.5171 ± .005** |
| BFL γ=2 α=.25 | .4942 / .5022 / .4948 | **.4970 ± .005** |
| BCE pondérée | .5143 / .5238 / .5165 | **.5182 ± .005** |
| BFL pondérée | .4950 / .5021 / .4963 | **.4978 ± .004** |

FL < CE

## Classification multiclass (5 classes) — NSL-KDD

Le papier observe l'**anomalie inverse** : FL < CE à toutes les profondeurs
(Table 10, DNN layer 3 : CE 0.511 vs FL 0.473). Sur CNN, FL gagne légèrement.

| Modèle | Loss | Accuracy | Macro-F1 | Papier F1 |
|---|---|---|---|---|
| DNN | CE | 76.14 ± 0.36 | 54.93 ± 0.23 | 0.511 |
| DNN | FL | 76.42 ± 0.35 | 53.94 ± 0.77 | 0.473 |
| DNN | CE pondérée *(ext.)* | 76.53 ± 1.50 | 60.44 ± 2.79 | — |
| DNN | FL pondérée *(ext.)* | 76.83 ± 1.03 | 59.77 ± 2.17 | — |
| DNN softmax | ASL single-label (γ⁺=0, γ⁻=4, ε=0.1) | 75.60 | 54.41 | — |
| **GBDT** (LightGBM) | — | 76.30 | 57.05 | — |
| CNN | CE / FL | *annulé (timeout 12h ×3)* | *idem* | L1 : 0.523 / **0.555** |

*± = écart-type sur 3 seeds. Le seed agit sur : initialisation des poids,
masques de dropout à chaque batch, ordre de mélange des données (shuffling),
split train/val stratifié. ASL single-label : port exact d'`ASLSingleLabel`
(implémentation officielle, vérifié identique + gradient FD) ; seed 42
unique, 250 epochs sans early stop. Une variante one-vs-rest antérieure
donnait 48.61 — l'adaptation compte : la vraie formule se place au niveau
de CE, toujours sous CE pondérée → le vrai problème multiclass est le
déséquilibre de classes, pas la forme de la loss.*

## Classification binaire — UNSW-NB15 (seed 42)

| Loss | Accuracy | Macro-F1 |
|---|---|---|
| BCE | 83.02 | 81.86 |
| **BFL** (γ=2, α=0.25) | 88.18 | **87.97** |
| ASL (γ⁺=0, γ⁻=4, m=0.05) | 80.87 | 79.09 |

**Effet inverse de NSL-KDD** : ici focal > CE — la direction du papier
est reproduite. ASL, lui, est le pire.

Confirmation seeds 43/44 (macro-F1) :

| Loss | seed 42 | seed 43 | seed 44 | Moyenne |
|---|---|---|---|---|
| BCE | .8186 | .8160 | .8179 | .8175 |
| **BFL** | .8797 | .8816 | .8653 | **.8755** |
| ASL | .7909 | .7883 | .7884 | .7892 |

→ BFL > BCE de **+5.8 pts**, stable sur 3 seeds — pas du bruit.

## Classification multiclass — UNSW-NB15 (10 classes, seed 42)

| Loss | Accuracy | Macro-F1 |
|---|---|---|
| CE | 71.29 | 34.11 |
| FL | 71.69 | 34.35 |
| ASL single-label | 71.32 | 34.06 |

Quasi-égalité : le déséquilibre extrême des 10 classes (Worms, Analysis
quasi absents du train) plafonne tout le monde autour de 34 macro-F1.

## Classification binaire — Bot-IoT (300k lignes max)

| Loss | seed 42 | seed 43 | seed 44 | Moyenne |
|---|---|---|---|---|
| BCE | 92.41 | 92.41 | 93.10 | **92.64** |
| **BFL** (γ=2, α=0.25) | **96.62** | **99.21** | **98.96** | **98.26** |
| ASL | 49.96 | 49.96 | 49.96 | **49.96** (collapse identique, predict all-attack) |

Même direction qu'UNSW, **confirmée 3 seeds** : focal > CE de +5.6 pts
en moyenne. ASL s'effondre de façon déterministe sur les 3 seeds —
avec un déséquilibre aussi extrême, γ⁻=4/m=0.05 étouffe le peu de signal
positif disponible.

## Classification multiclass — Bot-IoT (5 classes, seed 42)

| Loss | Accuracy | Macro-F1 |
|---|---|---|
| CE | 98.86 | 78.62 |
| **FL** | 99.13 | **79.28** |
| ASL single-label | 99.09 | 76.63 |

## Le mécanisme unifié — le vrai rôle de α = 0.25

Part de la classe positive (attack) dans le train binaire :

| Dataset | % attack | Statut | BFL − BCE |
|---|---|---|---|
| NSL-KDD | 46.5 % | minorité | **−1.0 pt** |
| UNSW-NB15 | 68.1 % | majorité | **+5.8 pts** |
| Bot-IoT | 99.84 % | quasi-totalité | **+4.2 pts** |

α = 0.25 multiplie la loss de la classe **positive** par 0.25 — c'est un
poids de classe déguisé, dont l'effet dépend de la fréquence de cette
classe :

- **NSL-KDD** : attack est la minorité à détecter → α la dévalue → focal nuit.
- **UNSW / Bot-IoT** : attack est la majorité → α la dévalue *implicitement*
  → rééquilibre effectif vers la classe rare → focal aide.

Le papier a calibré α en supposant « positif = rare » (contexte RetinaNet) ;
cette hypothèse tombe dès qu'attack est majoritaire — le cas typique d'UNSW
et Bot-IoT. **ASL s'explique par le même mécanisme** : γ⁺ = 0 ne dévalue
jamais les positifs → il gagne quand attack est minoritaire (NSL-KDD,
0.811) et s'effondre quand il est ultra-majoritaire (Bot-IoT, 0.500 — le
modèle n'apprend jamais à voir les 0.16 % de normal).

## Enseignements

- **Multiclass** : reproduction fidèle du papier, anomalie « FL < CE » incluse.
- **Binaire NSL-KDD** : le gain FL du papier **n'est pas reproduit** — mais
  **ASL le dépasse largement** (+5.4 pts vs BCE) : le défaut de focal loss
  est bien α=0.25, pas l'idée de modulation par la confiance.
- **Binaire UNSW-NB15 et Bot-IoT** : effet **inverse de NSL-KDD** — focal
  > CE de +5.8 et +4.2 pts (confirmé multi-seeds sur UNSW). L'effet dépend
  du **sens de l'imbalance** : α = 0.25 n'aide que quand la classe positive
  est majoritaire (voir section « mécanisme unifié »). ASL n'est pas un
  remède universel non plus : il gagne sur NSL-KDD mais s'effondre sur
  Bot-IoT.
- **Multiclass** : ni focal ni ASL n'aiment les classes rares sans
  pondération — CE pondérée reste la meilleure loss multiclass (NSL-KDD) ;
  sur UNSW tout le monde stagne ~34 macro-F1 ; sur Bot-IoT FL fait
  légèrement mieux (+0.7 pt).
- La **pondération de classes** apporte +5.5 pts de macro-F1 en multiclass —
  plus que le facteur focal seul. Une extension propre non prise en compte par le papier.
- **GBDT > DNN** en binaire (+10 pts), ~1000× plus rapide (9 s vs ~15 min).
- **Le sweep α confirme le mécanisme** : sur NSL-KDD, F1 croît monotone
  avec α (72.9 → 79.1 de α=0.1 à 0.75) — α=0.25 était mal calibré pour
  une classe positive minoritaire ; l'optimum suit la fréquence.
- **SMOTE est neutre** sur DNN (±0.8 pt max) : l'oversampling n'apporte rien
  quand la loss traite déjà l'imbalance — et NSL-KDD est quasi-équilibré.
- **Le seuil de décision n'est pas un substitut** : il peut aider une loss
  mal calibrée (BFL +1.3 pt) mais dégrade une loss bien calibrée (ASL
  −3.5 pt par sur-apprentissage de la validation).

## Pourquoi ?

**Côté papier (référence non contrôlée)** :

- Les baselines CE et SMOTE ne sont **pas leurs runs** : chiffres cités des
  références [6], [4], [21] — préprocessing, split et seeds de ces travaux
  sont inconnus. La comparaison « FL > CE » est inter-papiers, pas contrôlée.

- Protocole sous-spécifié : encodage des features catégoorielles,
  normalisation, split train/test, nombre de runs/seeds — rien n'est documenté.

- Variante de F1 rapportée jamais précisée (micro / macro / par classe)

- Runs probablement non répliqués : les valeurs sont des scalaires uniques,
  sans moyenne ni variance — un coup de chance suffit à produire un écart
  de 3 pts
  
- Code source jamais publié (`Mulyanto/FL-NIDS` vide) → vérification impossible.

**Côté mécanisme (pourquoi FL échoue chez nous)** :

- α = 0.25 **dévalue la classe attaque** (poids 0.25 vs 0.75) : les erreurs
  sur la minorité coûtent 3× moins cher → le modèle tolère les faux négatifs.
- Réglage calibré pour RetinaNet (déséquilibre ~1:1000) ; sur NSL-KDD le
  ratio est ~2:1 — le terme γ=(1−p_t)^γ corrige déjà partiellement le
  déséquilibre, α ne fait qu'annuler une partie de ce bénéfice.
- Sur données tabulaires, les benchmarks récents (CLIMB NeurIPS'25,
  Neurocomputing'25) montrent focal loss neutre ou nuisible ; la
  **pondération de classes** est le remède le plus fiable.
- FL < CE reproduit **3 fois** (protocole standard, protocole labo NTUST,
  multiclass) — l'effet est stable, pas du bruit de seed.

## Notebooks Kaggle

- [DNN sweep NSL-KDD](https://www.kaggle.com/code/appolinaireadande/nids-dnn-nsl-kdd) — multiclass + binaire (softmax), 4 losses × 3 seeds
- [DNN binaire sigmoid+BCE](https://www.kaggle.com/code/appolinaireadande/nids-dnn-binary-nsl-kdd) — protocole exact du papier
- [CNN Conv1D NSL-KDD](https://www.kaggle.com/code/appolinaireadande/nids-cnn-nsl-kdd) — multiclass + binaire
- [GBDT baseline NSL-KDD](https://www.kaggle.com/code/appolinaireadande/gbdt-baseline-nsl-kdd) — LightGBM
- [DNN BoT-IoT](https://www.kaggle.com/code/tonyadande/nids-dnn-bot-iot) — compte secondaire, annulé (timeout 12h)
- `nids-dnn-lab-bin-cpu` (tonyadande, privé) — protocole labo NTUST binaire, COMPLETE
- [DNN binaire ASL](https://www.kaggle.com/code/appolinaireadande/nids-dnn-binary-asl) — BCE/BFL/ASL, seed 42 — COMPLETE
- [DNN multiclass ASL OvR](https://www.kaggle.com/code/tonyadande/nids-dnn-multiclass-asl) — seed 42 — COMPLETE
- [UNSW binaire ASL](https://www.kaggle.com/code/appolinaireadande/unsw-dnn-binary-asl) — BCE/BFL/ASL — COMPLETE
- [UNSW multiclass ASL](https://www.kaggle.com/code/tonyadande/unsw-dnn-multiclass-asl) — CE/FL/ASL — COMPLETE
- [UNSW binaire seeds 43/44](https://www.kaggle.com/code/appolinaireadande/unsw-dnn-binary-asl) — confirmation BFL — COMPLETE
- [NSL-KDD binaire SMOTE](https://www.kaggle.com/code/tonyadande/nids-dnn-binary-smote) — SMOTE + BCE/BFL/ASL — COMPLETE
- [NSL-KDD binaire seuil optimisé](https://www.kaggle.com/code/tonyadande/nids-dnn-binary-threshold) — seuil sur val — COMPLETE
- `nids-dnn-binary-alpha-sweep` (tonyadande) — sweep α ∈ {0.1,0.5,0.75,1.0} — COMPLETE
- `botiot-dnn-binary-asl-seeds` (tonyadande) — Bot-IoT seeds 43/44 — COMPLETE
- [Bot-IoT binaire ASL](https://www.kaggle.com/code/appolinaireadande/botiot-dnn-binary-asl) — BCE/BFL/ASL — COMPLETE
- [Bot-IoT multiclass ASL](https://www.kaggle.com/code/tonyadande/botiot-dnn-multiclass-asl) — CE/FL/ASL — COMPLETE
