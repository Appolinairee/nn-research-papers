# Competitions Zindi pertinentes

## Historique直接 pertinent (même famille de problème)

| Comp | Problème | Équilibre | Enseignements des gagnants (déjà documentés dans nos autres projets) |
|---|---|---|---|
| **AI4EAC Liquidity Stress** (Zindi, mars 2026, $7 500) | stress financier binaire depuis historique mobile money | 15% positifs | Gagnant : 926 features engineerées + CatBoost/HistGB blend + **isotonic calibration** → notre record 0.7364 LB. Voir `~/Projects/challenges/Financial_Stress_Prediction_Challenge/docs/RESEARCH.md` |
| **Financial Stress Prediction** (Zindi, en cours, deadline 27 déc. 2026) | même dataset, édition actuelle | 15% | même famille — isolation forest / gradient boosting dominent |
| **TelcoRetrieve** (en cours, 13 jan. 2027) | RAG 3GPP — hors sujet pour ce projet | — | — |
| **AI Agents for RAN** (en cours, ~5 fév. 2027) | agent LLM réseau — hors sujet | — | — |
| **AMD Physical AI Safety** | risque proximité robot | — | trajectory forecasting |
| **FarmEdge TinyML** | crop yield ESP32 | — | contrainte edge |

## Pattern observé chez nous sur Zindi tabulaire

- **LightGBM/CatBoost + feature engineering massif** = gagnant régulier
- Les approches "exotiques" (loss custom, NN from scratch) ne gagnent pas
- Calibration isotonic = +0.02-0.04 fiable
- Notre stack from scratch (NumPy/CuPy) n'est pas compétitive sur
  tabulaire vs GBDT — sauf pour l'aspect recherche/reproduction

## Verdict

Pas de comp Zindi NIDS/imbalance directe. La famille "tabulaire
déséquilibré" (Financial Stress, AI4EAC) est la plus proche — et nos
recherches y ont déjà montré que GBDT+FE domine. Pour le projet
nn-research, l'intérêt est méthodologique (reproduire un papier), pas
compétitif.
