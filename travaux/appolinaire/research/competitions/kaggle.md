# Competitions Kaggle pertinentes

## Actives ou récentes (idées transposables)

| Comp | Problème | Métrique | Pertinence |
|---|---|---|---|
| Playground S6E7 "Student Health Risk" | tabulaire 3 classes très déséquilibré (86/8/6) | balanced accuracy | writeup montre : **class weights = +0.07 OOF** ; OOF > LB probing ; 18 modèles ensemblés (LGBM/XGB/CatBoost/FT-Transformer/RealMLP) |
| Playground S3E4 "Credit Card Fraud" | binaire extrême (~0.17% positifs) | AUC | focal loss / class weights classiques ; pseudo-labeling |
| Playground S3E12 "Kidney Stone" | binaire tabulaire | ROC-AUC | standard |
| Playground S4E7 "Insurance Cross Selling" | binaire 88/12 | AUC | stratification target |

## Insight récurrent des writeups tabulaires

- **CV/OOF fait foi, pas le LB** (règle explicite S6E7)
- Class-balanced weights batent focal loss en tabulaire déséquilibré
- Les gains viennent de : features engineering + GBDT + calibration
  (isotonic) + ensembling — pas de la loss exotique
- FT-Transformer / RealMLP / TabNet apparaissent dans les ensembles
  gagnants — nos MLP from scratch sont en retard architectural

## Piste "competition" pour le projet

Pas de comp NIDS active trouvée. La plus proche famille : Playground
séries (tabulaire synthétique déséquilibré). Une comp Zindi/Kaggle sur
données tabulaires déséquilibrées permettrait de **valider les techniques
sur un benchmark public avec leaderboard** — alternative à reproduire
des papiers invérifiables.
