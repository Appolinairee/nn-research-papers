"""Vérifie pourquoi la pondération change si peu le naïve Bayes gaussien.

Hypothèse : avec des poids constants dans chaque classe, la pondération ne change
que les a priori (la part supposée de chaque classe). Si l'écart de vraisemblance
entre les deux meilleures classes est bien plus grand que l'écart des log a priori,
les décisions ne bougent presque pas.

Usage : python -I outils/verifier_priors_nb.py <dossier contenant les CSV UNSW-NB15>
(prétraitement simplifié : one-hot sur proto, service, state, puis centrage-réduction)
Résultat obtenu le 18/12/2026 : écart médian 246,4 contre 6,1 ; 0,31 % des prédictions changent.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

dossier = Path(sys.argv[1])
a, b = pd.read_csv(dossier / "UNSW_NB15_training-set.csv"), pd.read_csv(dossier / "UNSW_NB15_testing-set.csv")
tr, te = (a, b) if len(a) > len(b) else (b, a)  # certains miroirs inversent les noms

y, yt = tr.attack_cat.str.strip(), te.attack_cat.str.strip()
X = tr.drop(columns=["id", "attack_cat", "label"])
Xt = te.drop(columns=["id", "attack_cat", "label"])
tout = pd.get_dummies(pd.concat([X, Xt]), columns=["proto", "service", "state"]).astype("float32")
X, Xt = tout.iloc[: len(X)], tout.iloc[len(X):]
sc = StandardScaler().fit(X)
X, Xt = sc.transform(X), sc.transform(Xt)

std = GaussianNB().fit(X, y)
pond = GaussianNB().fit(X, y, sample_weight=compute_sample_weight("balanced", y))

print("a priori standard :", dict(zip(std.classes_, std.class_prior_.round(4))))
print("a priori pondéré  :", dict(zip(pond.classes_, pond.class_prior_.round(4))))
log_prior = np.log(std.class_prior_)
print("plus grand écart de log a priori :", round(float(log_prior.max() - log_prior.min()), 1))

vraisemblance = std.predict_joint_log_proba(Xt) - log_prior
tri = np.sort(vraisemblance, axis=1)
print("écart médian entre les 2 meilleures classes :", round(float(np.median(tri[:, -1] - tri[:, -2])), 1))
print("prédictions changées par la pondération :",
      round(float((std.predict(Xt) != pond.predict(Xt)).mean() * 100), 2), "%")
