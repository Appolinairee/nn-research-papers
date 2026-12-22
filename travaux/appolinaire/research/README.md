# Recherche — Problème initial : classification déséquilibrée (NIDS / tabulaire)

Document de référence créé le 2026-12-22. Problème : reproduire puis dépasser le
papier « Effectiveness of Focal Loss for Minority Classification » (FL-NIDS,
Symmetry 2021) — la reproduction DNN n'a pas montré de gain FL, le GBDT domine.

Méthode reprise des autres projets (fongbe-tonal-asr `research/`,
Financial_Stress `docs/RESEARCH.md`, TelcoRetrieve `docs/RESEARCH.md`) :
1. cartographier les articles de la famille (perte, déséquilibre, domaine)
2. lister les comps Kaggle/Zindi où ces techniques s'appliquent
3. synthétiser ce qui a marché ailleurs → plan d'expériences

## Contenu

| Fichier | Contenu |
|---|---|
| `articles/focal-loss.md` | Focal loss : papier source, variantes, critiques, verdicts benchmarks |
| `articles/desequilibre-tabulaire.md` | Littérature large : losses, resampling, benchmarks CIL tabulaire |
| `articles/nids.md` | NIDS profond : SOTA, reproductibilité, datasets |
| `competitions/kaggle.md` | Comps Kaggle pertinentes (imbalance, tabulaire, NIDS) |
| `competitions/zindi.md` | Comps Zindi pertinentes |
| `methode.md` | Ce qui a marché sur nos autres projets → transposition |
| `plan_de_test.md` | Expériences concrètes proposées, ordonnées par coût/bénéfice |

## Résultats déjà acquis (rappel)

- DNN multiclass : reproduction fidèle de l'anomalie FL < CE du papier
- DNN binaire : FL < CE (~−1.9 pts), **inverse** du papier (+3 pts)
- GBDT (LightGBM) : bat le DNN de +10 pts en binaire
- CNN : jamais abouti (3 timeouts 12h Kaggle)
- Le papier : baselines CE/SMOTE **citées** d'autres papiers, protocole
  sous-spécifié, code FL-NIDS jamais publié (repo GitHub vide)
