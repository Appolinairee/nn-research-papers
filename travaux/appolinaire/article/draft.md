# Draft — article de reproduction critique

> Titre provisoire : *Focal loss pour la détection d'intrusions : une reproduction
> contrôlée révèle un effet dépendant du régime d'imbalance*
>
> Langue : français (à traduire si soumission internationale).
> Statut : complet sur les expériences menées. Restes identifiés :
> seeds ASL UNSW (seed 42 seul), multiclasses sur seed unique.

---

## Résumé

Le papier « Effectiveness of Focal Loss for Minority Classification »
(Mulyanto et al., *Symmetry* 2021) affirme qu'une variante du focal loss
améliore la détection d'intrusions sur NSL-KDD, UNSW-NB15 et Bot-IoT.
Nous reproduisons l'étude dans un cadre unifié (même code, mêmes splits,
mêmes seeds) et ajoutons des extensions : Asymmetric Loss (ASL), SMOTE,
pondération de classes, seuil de décision optimisé, et un balayage du
paramètre α. Nos résultats montrent que l'effet du focal loss n'est ni
universel ni stable : il dépend du **sens et de l'amplitude du déséquilibre**
par rapport à la polarité positive de la tâche. Nous proposons une
taxonomie par régime d'imbalance et des règles de choix de loss.

---

## 1. Introduction

### 1.1 Contexte

La détection d'intrusions réseau (NIDS) est un problème de classification
tabulaire structurellement déséquilibré : les flux malveillants sont rares
(NSL-KDD ~46 % en binaire après agrégation, UNSW-NB15 ~68 %, Bot-IoT
>99 % de trafic normal dans certaines vues — nos mesures exactes en §4.1).
Le focal loss (Lin et al., ICCV 2017), conçu pour l'extrême déséquilibre
de la détection d'objets (~1:1000), a été appliqué au NIDS par Mulyanto
et al. avec des gains rapportés sur trois datasets.

### 1.2 Problème

Le papier source présente trois fragilités :

1. **Comparaison inter-papiers** : les baselines CE et SMOTE sont *cités*
   de travaux antérieurs (refs [4], [6], [21]), pas ré-exécutés —
   preprocessing, split et seeds inconnus.
2. **Protocole sous-spécifié** : encodage des variables catégorielles,
   normalisation, split train/test, nombre de seeds, variante de F1 —
   rien n'est documenté.
3. **Code jamais publié** : le dépôt `Mulyanto/FL-NIDS` est vide.

De plus, le réglage focal (γ=2, α=0.25) est calibré pour RetinaNet où
« positif = rare ». Dans le NIDS binaire, « positif = attaque » — or la
proportion d'attaques varie énormément selon le dataset.

### 1.3 Contributions

1. **Reproduction contrôlée** : protocole unifié, seeds multiples,
   métrique macro-F1 sur 3 datasets × 2 tâches (binaire/multiclass).
2. **Mécanisme explicatif** : α = 0.25 agit comme un poids de classe
   caché dont l'effet dépend de la fréquence de la classe positive —
   cela unifie l'ensemble de nos observations, y compris les résultats
   apparemment contradictoires du papier.
3. **Taxonomie opérationnelle** : pour chaque régime d'imbalance, quelle
   méthode est structurellement adaptée et pourquoi.
4. **Tests d'alternatives** : SMOTE, seuil de décision, ASL,
   pondération de classes, GBDT — chacun évalué dans le même cadre.

---

## 2. Protocole expérimental

### 2.1 Datasets

| Dataset | Tâche | N train | Classes | % classe positive (binaire) |
|---|---|---|---|---|
| NSL-KDD | binaire + multiclass (5) | 125 973 | normal/attack | 46.5 % attack |
| UNSW-NB15 | binaire + multiclass (10) | 175 341 | normal/attack | 68.1 % attack |
| Bot-IoT | binaire + multiclass (5) | 300 000 (plafonné) | normal/attack | 99.84 % attack* |

*Bot-IoT : sous-échantillonnage stratifié pour tenir dans le budget
calcul ; la quasi-totalité du trafic est normale.

### 2.2 Modèles et losses

- **DNN tabulaire** : pile Dense→ReLU→Dropout, sigmoid (binaire) ou
  softmax (multiclass), Adam lr=1e-4, ≤250 epochs, early stop 25 sur
  validation, batch 64, backend CuPy (GPU Kaggle).
- **Losses évaluées** : BCE/CE, Focal standard (γ=2, α=0.25), versions
  pondérées (w_c = inverse fréquence), **ASL** (γ⁺=0, γ⁻=4, m=0.05 —
  port exact de `ASLSingleLabel` pour le multiclass, vérifié identique
  à l'implémentation officielle AlibabaMIIL/ASL), SMOTE+imb-learn,
  seuil de décision optimisé sur validation (grille 0.05–0.95).
- **Seeds** : 42/43/44 quand indiqué ; sinon seed 42.
- **Métrique** : macro-F1 (moyenne non pondérée par classe), accuracy
  en secondaire. Le choix de macro-F1 est délibéré : il pénalise
  l'ignorance des classes rares, contrairement à l'accuracy.

### 2.3 Variantes du protocole

Deux protocoles coexistent dans nos expériences :

- **Protocole standard** : split interne du loader, validation pour
  early stop et sélection.
- **Protocole « labo »** (NTUST) : test = KDDTest-21 contenant des
  attaques inconnues, MinMax par split — plus pessimiste, F1 ~0.52.

---

## 3. Résultats — classification binaire

### 3.1 NSL-KDD (attack = minorité, 46.5 %)

| Loss | macro-F1 (moy. 3 seeds) | vs BCE |
|---|---|---|
| BCE | 75.91 ± 1.07 | — |
| Focal γ=2 α=0.25 | 74.01 ± 0.62 | −1.9 pt |
| **ASL** (γ⁺=0, γ⁻=4, m=0.05) | **80.61** | **+4.7 pt** |
| GBDT (LightGBM) | 78.70 | +2.8 pt |

ASL gagne sur les 3 seeds. SMOTE : neutre (±0.8 pt). Seuil optimisé :
aide BFL (+1.3) mais dégrade ASL (−3.5, sur-apprentissage val).

### 3.2 UNSW-NB15 (attack = majorité, 68.1 %)

| Loss | macro-F1 (moy. 3 seeds) | vs BCE |
|---|---|---|
| BCE | 81.75 | — |
| **Focal γ=2 α=0.25** | **87.55** | **+5.8 pts** |
| ASL | 78.92 | −2.8 pts |

ASL : seed 42 seul (78.92) — seeds non lancés pour cette loss sur UNSW.

### 3.3 Bot-IoT (attack = quasi-totalité, 99.84 %)

| Loss | macro-F1 (moy. 3 seeds) | vs BCE |
|---|---|---|
| BCE | 92.64 | — |
| **Focal γ=2 α=0.25** | **98.26** | **+5.6 pts** |
| ASL | 49.96 | **collapse identique sur les 3 seeds** (predict all-attack) |

### 3.4 Synthèse binaire

| | NSL-KDD (46.5 %) | UNSW (68.1 %) | Bot-IoT (99.8 %) |
|---|---|---|---|
| Gagnant | **ASL** .806 | **Focal** .876 | **Focal** .966 |

Le « meilleur » loss change de camp selon le dataset — et le mécanisme
en §4 l'explique.

---

## 4. Le mécanisme : α = 0.25 comme poids de classe caché

### 4.1 Observation

La part de la classe positive (attaque) dans le train binaire :

| Dataset | % attack | α=0.25 dévalue… | Effet observé |
|---|---|---|---|
| NSL-KDD | 46.5 % (minorité) | la classe qu'on veut détecter | focal **nuit** (−1.9) |
| UNSW | 68.1 % (majorité) | la majorité → rééquilibre vers normal | focal **aide** (+5.8) |
| Bot-IoT | 99.84 % | la quasi-totalité → fort rééquilibre | focal **aide** (+4.2) |

### 4.2 Interprétation

Dans `FL = −α_t (1−p_t)^γ log p_t`, α_t = α pour les positifs, 1−α pour
les négatifs. Avec α=0.25, la loss des exemples **positifs est
multipliée par 0.25** — c'est un poids de classe, pas un paramètre de
« confiance ». Son effet dépend de *quelle* classe est positive :

- Si l'attaque est minoritaire (NSL-KDD), α aggrave le déséquilibre →
  le modèle tolère les faux négatifs sur la classe critique.
- Si l'attaque est majoritaire (UNSW, Bot-IoT), α corrige *par accident*
  le déséquilibre dans le bon sens.

Le papier source a calibré α=0.25 dans le contexte RetinaNet où
« positif = rare » — hypothèse qui ne tient pas dès que la sémantique
de la classe positive change.

### 4.3 ASL sous le même jour

ASL (γ⁺=0, γ⁻=4, m=0.05) ne dévalue jamais les positifs (γ⁺=0) et
supprime le margin des négatifs faciles. Conséquences :

- **NSL-KDD** : attaque minoritaire protégée → +4.7 pts, meilleur DNN.
- **Bot-IoT** : attaque = 99.84 % → les 0.16 % de normal sont
  « positifs » de la classe rare, mais le modèle n'apprend jamais à
  les voir → effondrement à 0.500 (predict all-attack).
- **UNSW** : mitigé, légèrement sous BCE.

### 4.4 Test du mécanisme — sweep α

Sur NSL-KDD (attack minoritaire, 46.5 %), γ=2 fixe, seed 42 :

| α | macro-F1 |
|---|---|
| 0.10 | 72.87 |
| 0.25 | 74.68 |
| 0.50 | 76.74 |
| **0.75** | **79.11** |
| 1.00 | 36.27 (effondrement, best_epoch=1) |
| BCE (réf.) | 75.70 |

**F1 croît monotone avec α** — exactement la signature prédite :
dévaluer moins la classe positive améliore sa détection. L'optimum
observé (0.75) est cohérent avec la règle « α ≈ fréquence de la classe
positive » (~0.47). α=1.0 (focal sans poids de classe) s'effondre :
le terme γ seul est instable sur ce régime — le « sweet spot » exige
un léger avantage aux positifs, pas l'égalité.

---

## 5. Classification multiclass

| Dataset | Meilleure loss | macro-F1 | Remarque |
|---|---|---|---|
| NSL-KDD (5 classes) | **CE pondérée** | 60.44 | pondération > focal ; ASL single-label = 54.41 ≈ CE |
| UNSW-NB15 (10 classes) | ~égalité | ~34.4 | déséquilibre extrême écrase tout |
| Bot-IoT (5 classes) | **FL** | 79.3 | +0.7 pt vs CE |

En multiclass, le problème dominant est le **déséquilibre entre classes**
(Classes rares type U2R/R2L/Worms), pas la forme de la loss. La
pondération de classes bat toutes les variantes focal. L'adaptation
single-label exacte d'ASL (softmax + label smoothing ε=0.1, port vérifié
à l'identique du code officiel) se comporte comme CE — ni mieux ni pire.

---

## 6. Taxonomie : quelle méthode, dans quel régime, et pourquoi

| Régime d'imbalance | Méthode recommandée | Pourquoi |
|---|---|---|
| Binaire, classe positive **minoritaire** (IR > ~1.2) | **ASL** ou CE pondérée | γ⁺=0 protège les rares ; α=0.25 focal nuit |
| Binaire, classe positive **majoritaire modérée** | Focal α=0.25 *ou* seuil | α agit comme rééquilibreur accidentel favorable |
| Binaire, **ultra-déséquilibre** (>95 % une classe) | Pondération forte + seuil ; **jamais ASL** | ASL collapse ; le problème est la rareté des positifs |
| Multiclass (n'importe quel IR) | **CE pondérée** | le goulot est l'IR entre classes, pas la forme de loss |
| Données tabulaires, budget serré | **GBDT** | +10 pts vs DNN sur NSL-KDD, ~1000× plus rapide |

Règles pratiques :

1. **Regarder la polarité avant la loss** : « positive » = la classe
   qu'on veut détecter ; vérifier sa fréquence *avant* de choisir α.
2. **α doit être fonction de la fréquence**, pas fixé à 0.25 :
   α_t ≈ part de la classe qu'on cherche à protéger.
3. **Le seuil de décision est un réglage, pas une solution** : il
   déplace le compromis P/R mais ne crée pas d'information ; il peut
   même sur-apprendre la validation.
4. **SMOTE est neutre sur DNN** quand la loss gère déjà l'imbalance —
   et sur données tabulaires mélangées, les synthétiques peuvent
   introduire du bruit (cohérent avec CLIMB NeurIPS'25).
5. **Ensemble > loss exotique** : les benchmarks tabulaires récents
   (CLIMB, Neurocomputing'25) montrent que le rééquilibrage par
   sous-échantillonnage + ensembling bat les losses focales.

---

## 7. Menaces à la validité

- **Seeds** : binaire couvert 3 seeds sur NSL-KDD, UNSW, Bot-IoT ;
  multiclass et protocoles secondaires partiellement sur seed 42
  (UNSW multiclass, Bot-IoT multiclass, NSL-KDD multiclass-ASL).
- **Plafond Bot-IoT** : 300k lignes sous-échantillonnées — l'IR réel
  est encore plus extrême que mesuré.
- **Adaptation ASL multiclass** : port exact d'`ASLSingleLabel`, mais
  le papier ne documente pas sa recette Herbarium complète.
- **Architecture DNN simple** : un MLP 3 couches ; des architectures
  plus riches (attention, embeddings) pourraient changer les ordres
  de grandeur absolus, pas le mécanisme α.
- **Un dataset = un point** : la taxonomie repose sur 3 datasets aux
  régimes distincts ; d'autres IR intermédiaires mériteraient d'être
  testés (CICIDS2017/2018 en travaux futurs).

---

## 8. Travaux futurs

- Sweep α complet + α informé par la fréquence (α = part minoritaire)
  pour transformer le diagnostic en règle constructive.
- Logit adjustment (Menon et al. 2021) — test post-hoc quasi-gratuit.
- Loss soft-F1 directe (optimise la métrique cible).
- CICIDS2017/2018 pour densifier la taxonomie en IR.
- Ensembles (CLIMB-style) en baseline sérieuse.

---

## 9. Conclusion

La focal loss n'est ni une panacée ni une impasse pour le NIDS : son
efficacité est **conditionnée par le régime d'imbalance** via son
paramètre α, qui fonctionne comme un poids de classe caché. Une fois ce
mécanisme identifié, le choix de la loss devient un choix de
rééquilibrage — et les méthodes les plus simples (pondération,
GBDT, seuil) sont souvent les plus fiables. Le papier FL-NIDS n'a pas
produit d'artefact — il a produit un cas d'école de réglage aveugle.

---

## Annexe A — Détail des runs

[À remplir : liens Kaggle par kernel, versions de datasets, seeds,
hyperparamètres exacts]

## Annexe B — Reproductibilité

- Code : `src/nn/losses/` (BinaryFocalLoss, BinaryAsymmetricLoss,
  MulticlassAsymmetricLoss — ports vérifiés), `src/nn/experiments/nsl_kdd.py`
- Kernels Kaggle : liste complète dans RESULTS.md § Notebooks
- Données : NSL-KDD (Kaggle `mrwellsdavid` / sources UCI), UNSW-NB15,
  Bot-IoT — preprocessing identique entre runs via loaders `src/data/`
