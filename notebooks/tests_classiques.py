# %% [markdown]
# # Tests classiques : LinearSVC et naïve Bayes
#
# Projet scientifique S7, groupe 40. Part de Daniel AWAGA dans le plan d'équipe du 3/11.
#
# **Ce que fait ce notebook.** Il entraîne deux modèles classiques (scikit-learn) sur un jeu de
# données de détection d'intrusions, en classification binaire (normal ou attaque) et
# multiclasse (catégorie du trafic), avec trois variantes de traitement du déséquilibre :
#
# - **standard** : aucun traitement ;
# - **pondération** : chaque erreur sur une classe rare compte davantage (poids inversement
#   proportionnel à l'effectif de la classe, réglage `balanced` de scikit-learn). C'est
#   l'équivalent, pour ces modèles, de la CE pondérée absente de l'article de Mulyanto et al. ;
# - **SMOTE** : on fabrique des exemples artificiels des classes rares, par interpolation entre
#   un exemple rare et l'un de ses voisins de la même classe, **sur les données d'entraînement
#   seulement** (sinon de l'information du test passerait dans l'entraînement : fuite de données).
#
# **Les deux modèles.**
#
# - **LinearSVC** (machine à vecteurs de support linéaire) : cherche la frontière plane qui
#   sépare le mieux les classes, avec la plus grande marge possible. En multiclasse, elle
#   apprend une frontière par classe (« une classe contre toutes les autres »).
# - **Naïve Bayes gaussien** : calcule la probabilité de chaque classe à partir des
#   caractéristiques, en supposant qu'elles sont indépendantes entre elles et qu'elles suivent
#   chacune une loi normale dans chaque classe. Hypothèse « naïve », rarement vraie sur du trafic.
#
# **Ce qu'on mesure.** Exactitude, précision, rappel et F1 en moyenne macro (chaque classe
# pèse pareil) et pondérée (chaque classe pèse selon son effectif), **le rappel de chaque
# classe** (absent de l'article), le taux de fausses alertes (trafic normal signalé comme
# attaque) et le taux de détection (attaques signalées comme attaques).
#
# Le jeu de données traité est fixé par la variable `JEU` de la cellule suivante.
#
# **Deux modes**, fixés par la variable `MODE` :
#
# - `grille` : les 60 entraînements de la grille, avec les réglages par défaut (C = 1) ;
# - `reglage_c` : pour LinearSVC seulement, on choisit C sur un jeu de validation (20 % de
#   l'entraînement), puis on réentraîne avec la valeur choisie et on mesure sur le test.
#   C règle la tolérance aux erreurs d'entraînement : petit C, frontière plus simple qui accepte
#   plus d'erreurs ; grand C, frontière qui colle davantage aux données d'entraînement.

# %%
JEU = "nslkdd"            # nslkdd, unsw ou botiot (fixé par outils/construire_notebooks.py)
MODE = "grille"           # grille ou reglage_c (fixé par outils/construire_notebooks.py)
GRAINES_SMOTE = [0, 1, 2]  # SMOTE est aléatoire : trois tirages pour mesurer la dispersion
GRILLE_C = [0.001, 0.01, 0.1, 1.0, 10.0]  # valeurs de C essayées en mode reglage_c
DOSSIER_SORTIE = "resultats" if MODE == "grille" else "reglage_c"
BESOIN_VALIDATION = MODE == "reglage_c"

import imblearn
from joblib import Parallel, delayed
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE

# %% INCLURE commun.py

# %% [markdown]
# ## 4. Entraînement et évaluation
#
# Pour chaque tâche, chaque variante et chaque modèle : entraînement, prédiction sur le test,
# calcul des mesures. SMOTE est tiré trois fois (graines 0, 1, 2) ; les deux autres variantes
# sont déterministes et ne tournent qu'une fois. Les résultats sont enregistrés au fur et à
# mesure, pour ne rien perdre si la session s'arrête.
#
# Réglages : LinearSVC avec C = 1, résolution du problème primal (`dual=False`, adaptée quand il
# y a beaucoup plus de lignes que de colonnes), 5 000 itérations au plus ; naïve Bayes gaussien
# par défaut. Pour naïve Bayes, la pondération passe par des poids par exemple
# (`sample_weight`). Comme ces poids sont identiques à l'intérieur d'une classe, ils ne changent
# que les probabilités a priori des classes, pas les moyennes et variances estimées
# (vérifié dans `outils/verifier_priors_nb.py`).

# %%

def entrainer(nom, X, y, ponderation, C=1.0):
    if nom == "LinearSVC":
        m = LinearSVC(C=C, dual=False, max_iter=5000,
                      class_weight="balanced" if ponderation else None)
        poids = None
    else:
        m = GaussianNB()
        poids = compute_sample_weight("balanced", y) if ponderation else None
    with warnings.catch_warnings(record=True) as alertes:
        warnings.simplefilter("always", ConvergenceWarning)
        t = time.time()
        m.fit(X, y, sample_weight=poids)
        duree = time.time() - t
    converge = not any(issubclass(a.category, ConvergenceWarning) for a in alertes)
    n_iter = int(np.max(m.n_iter_)) if nom == "LinearSVC" else None
    return m, duree, converge, n_iter


F_GLOBAL = os.path.join(SORTIE, "resultats.csv")
F_CLASSES = os.path.join(SORTIE, "par_classe.csv")
F_MATRICES = os.path.join(SORTIE, "matrices.json")
res_global, res_classes, matrices = [], [], {}


def enregistrer():
    pd.DataFrame(res_global).to_csv(F_GLOBAL, index=False)
    pd.DataFrame(res_classes).to_csv(F_CLASSES, index=False)
    with open(F_MATRICES, "w", encoding="utf-8") as fh:
        json.dump(matrices, fh)


for tache, (ytr, yte, normal) in (TACHES.items() if MODE == "grille" else []):
    classes = sorted(set(ytr) | set(yte))
    for variante in ["standard", "ponderation", "smote"]:
        for graine in (GRAINES_SMOTE if variante == "smote" else [None]):
            X, y = Xtr, ytr
            if variante == "smote":
                plus_petite = pd.Series(ytr).value_counts().min()
                t = time.time()
                X, y = SMOTE(random_state=graine,
                             k_neighbors=min(5, plus_petite - 1)).fit_resample(Xtr, ytr)
                print(f"  SMOTE graine {graine} : {len(ytr)} -> {len(y)} lignes "
                      f"({time.time() - t:.0f} s)")
            for nom in ["LinearSVC", "NaiveBayes"]:
                m, duree, converge, n_iter = entrainer(nom, X, y, variante == "ponderation")
                t = time.time()
                ypred = m.predict(Xte)
                duree_pred = time.time() - t
                globales, par_classe, cm = evaluer(yte, ypred, classes, normal)
                cle = {"jeu": JEU, "tache": tache, "modele": nom, "variante": variante,
                       "graine": graine}
                res_global.append({**cle, **globales, "n_entrainement": len(y),
                                   "temps_entrainement_s": round(duree, 1),
                                   "temps_prediction_s": round(duree_pred, 1),
                                   "converge": converge, "n_iter": n_iter})
                res_classes += [{**cle, **ligne} for ligne in par_classe]
                matrices[f"{tache}|{nom}|{variante}|{graine}"] = {"classes": classes,
                                                                    "matrice": cm}
                enregistrer()
                print(f"{tache:11s} {nom:10s} {variante:11s} graine={graine} | "
                      f"acc={globales['accuracy']:.4f} F1 macro={globales['f1_macro']:.4f} "
                      f"rappel macro={globales['rappel_macro']:.4f} | {duree:.0f} s"
                      + ("" if converge else " | NON CONVERGÉ"))
            del X, y

# %% [markdown]
# ## 4 bis. Réglage de C (mode `reglage_c` seulement)
#
# Pour chaque tâche et chaque variante de LinearSVC :
#
# 1. on entraîne avec chaque valeur de `GRILLE_C` sur 80 % de l'entraînement (SMOTE appliqué
#    à ces 80 % seulement, graine 0) et on mesure sur la validation ;
# 2. on retient la valeur qui donne le **meilleur F1 macro de validation** (à égalité, la plus
#    petite C, c'est-à-dire le modèle le plus simple) ;
# 3. on réentraîne avec cette valeur sur tout l'entraînement (SMOTE : graines 0, 1, 2) et on
#    mesure **une seule fois** sur le test, qui n'a servi à aucun choix.
#
# Les valeurs de C tournent en parallèle sur les cœurs disponibles. Contrôle gratuit : quand la
# valeur retenue est C = 1, les résultats de test des variantes standard et pondération doivent
# être identiques à ceux du mode `grille`.

# %%
def ajuster_et_mesurer(X, y, Xeval, yeval, classes, normal, ponderation, C, graine=None):
    if graine is not None:  # SMOTE fait dans le processus de travail, pour paralléliser
        X, y = SMOTE(random_state=graine,
                     k_neighbors=min(5, pd.Series(y).value_counts().min() - 1)).fit_resample(X, y)
    m, duree, converge, n_iter = entrainer("LinearSVC", X, y, ponderation, C)
    globales, par_classe, cm = evaluer(yeval, m.predict(Xeval), classes, normal)
    return globales, par_classe, cm, duree, converge, n_iter, len(y)


F_VALID = os.path.join(SORTIE, "validation.csv")
res_validation = []
for tache, (ytr, yte, normal) in (TACHES.items() if MODE == "reglage_c" else []):
    classes = sorted(set(ytr) | set(yte))
    ya, yv = ytr[idx_a], ytr[idx_v]
    for variante in ["standard", "ponderation", "smote"]:
        pond = variante == "ponderation"
        g0 = 0 if variante == "smote" else None
        t = time.time()
        sorties = Parallel(n_jobs=min(len(GRILLE_C), N_COEURS))(
            delayed(ajuster_et_mesurer)(Xa, ya, Xv, yv, classes, normal, pond, C, g0)
            for C in GRILLE_C)
        for C, (g, _, _, duree, conv, nit, n) in zip(GRILLE_C, sorties):
            res_validation.append({"jeu": JEU, "tache": tache, "modele": "LinearSVC",
                                   "variante": variante, "C": C, **g, "n_entrainement": n,
                                   "temps_entrainement_s": round(duree, 1), "converge": conv,
                                   "n_iter": nit})
            print(f"  validation {tache:11s} {variante:11s} C={C:<6} "
                  f"F1 macro={g['f1_macro']:.4f}" + ("" if conv else " | NON CONVERGÉ"))
        pd.DataFrame(res_validation).to_csv(F_VALID, index=False)
        C_choisi = max(zip(GRILLE_C, sorties),
                       key=lambda cs: (round(cs[1][0]["f1_macro"], 4), -cs[0]))[0]
        print(f"{tache} {variante} : C retenu = {C_choisi} ({time.time() - t:.0f} s)")

        graines = GRAINES_SMOTE if variante == "smote" else [None]
        finales = Parallel(n_jobs=min(len(graines), N_COEURS))(
            delayed(ajuster_et_mesurer)(Xtr, ytr, Xte, yte, classes, normal, pond, C_choisi, gr)
            for gr in graines)
        for graine, (g, pc, cm, duree, conv, nit, n) in zip(graines, finales):
            cle = {"jeu": JEU, "tache": tache, "modele": "LinearSVC", "variante": variante,
                   "graine": graine}
            res_global.append({**cle, "C": C_choisi, **g, "n_entrainement": n,
                               "temps_entrainement_s": round(duree, 1), "converge": conv,
                               "n_iter": nit})
            res_classes += [{**cle, "C": C_choisi, **ligne} for ligne in pc]
            matrices[f"{tache}|LinearSVC|{variante}|{graine}"] = {"classes": classes,
                                                                   "matrice": cm, "C": C_choisi}
            print(f"TEST {tache:11s} {variante:11s} C={C_choisi} graine={graine} | "
                  f"F1 macro={g['f1_macro']:.4f}" + ("" if conv else " | NON CONVERGÉ"))
        enregistrer()

# %% [markdown]
# ## 5. Résumé
#
# Moyenne sur les graines pour SMOTE (l'écart type apparaît dans `resultats.csv` en
# recalculant à partir des trois lignes). Le rappel par classe est le tableau qui manque à
# l'article : il dit, pour chaque catégorie, quelle part des cas réels le modèle retrouve.

# %%
g = pd.DataFrame(res_global)
cols = ["accuracy", "precision_macro", "rappel_macro", "f1_macro", "taux_fausses_alertes",
        "taux_detection"]
CLES = ["tache", "modele", "variante"] + (["C"] if MODE == "reglage_c" else [])
resume = g.groupby(CLES)[cols].mean().round(4)
resume.to_csv(os.path.join(SORTIE, "resume.csv"))
resume

# %%
pc = pd.DataFrame(res_classes)
rappel_classes = (pc.groupby(CLES + ["classe"])["rappel"].mean()
                  .unstack("classe").round(4))
rappel_classes.to_csv(os.path.join(SORTIE, "rappel_par_classe.csv"))
rappel_classes

# %%
with open(os.path.join(SORTIE, "environnement.json"), "w", encoding="utf-8") as fh:
    json.dump({"jeu": JEU, "mode": MODE, "python": platform.python_version(),
               "scikit_learn": sklearn.__version__, "imbalanced_learn": imblearn.__version__,
               "duree_totale_s": round(time.time() - t0)}, fh, indent=2)
print("Terminé en", round((time.time() - t0) / 60, 1), "min. Fichiers dans", SORTIE)
