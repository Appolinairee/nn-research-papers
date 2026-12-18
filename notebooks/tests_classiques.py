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

import os, re, glob, json, time, warnings, platform
import numpy as np
import pandas as pd
import sklearn, imblearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE

RACINE = os.environ.get("RACINE_DONNEES", "/kaggle/input")
SORTIE = os.path.join(os.environ.get("RACINE_SORTIE", "/kaggle/working"),
                      "resultats" if MODE == "grille" else "reglage_c", JEU)
N_COEURS = os.cpu_count() or 1
os.makedirs(SORTIE, exist_ok=True)
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__,
      "| imbalanced-learn", imblearn.__version__)


def trouver_tous(motif):
    """Tous les fichiers sous RACINE dont le nom correspond au motif (casse ignorée)."""
    chemins = glob.glob(os.path.join(RACINE, "**", "*"), recursive=True)
    return sorted(p for p in chemins
                  if os.path.isfile(p) and re.fullmatch(motif, os.path.basename(p), flags=re.I))


def trouver(motif):
    res = trouver_tous(motif)
    if not res:
        raise FileNotFoundError(f"Aucun fichier '{motif}' sous {RACINE}")
    if len(res) > 1:
        print(f"[info] plusieurs fichiers pour '{motif}', on prend le premier : {res}")
    return res[0]


# %% [markdown]
# ## 1. Chargement des données
#
# Chaque jeu est chargé avec **son découpage officiel entraînement / test**, quand il existe,
# pour rester comparable à la littérature. En mode `grille`, aucun hyperparamètre n'est réglé
# (valeurs par défaut, C = 1 pour LinearSVC) : pas besoin de jeu de validation. En mode
# `reglage_c`, 20 % de l'entraînement servent de validation (voir section 3).
#
# - **NSL-KDD** : `KDDTrain+` / `KDDTest+`. 41 caractéristiques, 5 catégories (normal, DoS,
#   Probe, R2L, U2R). Attention : le test contient des types d'attaques absents de
#   l'entraînement ; ils sont rangés dans leur famille (DoS, Probe, R2L, U2R).
# - **UNSW-NB15** : `training-set` / `testing-set` officiels (175 341 et 82 332 lignes). Dans
#   la copie Kaggle utilisée, les deux noms sont inversés : le chargeur rétablit le bon
#   découpage. 10 catégories (normal + 9 attaques).
# - **Bot-IoT** : version « 5 % » avec les 10 meilleures caractéristiques retenues par les
#   auteurs du jeu, plus le protocole. L'article annonce 15 caractéristiques, ce qui correspond
#   à ces 10 plus 5 identifiants de flux (protocole, adresses IP et ports source et
#   destination). **On écarte les adresses IP et les ports** : dans Bot-IoT, les attaquants
#   ont des adresses fixes, et un modèle qui les apprendrait reconnaîtrait des machines, pas des
#   comportements. 5 catégories : DDoS, DoS, Reconnaissance, Theft, Normal.

# %%
COLS_NSL = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
assert len(COLS_NSL) == 41

FAMILLES_NSL = {
    "normal": "normal",
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
                          "mailbomb", "processtable", "udpstorm"]},
    **{a: "Probe" for a in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]},
    **{a: "R2L" for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                          "warezclient", "warezmaster", "sendmail", "named", "snmpgetattack",
                          "snmpguess", "xlock", "xsnoop", "httptunnel", "worm"]},
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps",
                          "sqlattack", "xterm"]},
}

BOTIOT_10 = ["seq", "stddev", "N_IN_Conn_P_SrcIP", "min", "state_number", "mean",
             "N_IN_Conn_P_DstIP", "drate", "srate", "max"]
COLS_BOTIOT_COMPLET = [
    "pkSeqID", "stime", "flgs", "flgs_number", "proto", "proto_number", "saddr", "sport",
    "daddr", "dport", "pkts", "bytes", "state", "state_number", "ltime", "seq", "dur", "mean",
    "stddev", "sum", "min", "max", "spkts", "dpkts", "sbytes", "dbytes", "rate", "srate",
    "drate", "TnBPSrcIP", "TnBPDstIP", "TnP_PSrcIP", "TnP_PDstIP", "TnP_PerProto",
    "TnP_Per_Dport", "AR_P_Proto_P_SrcIP", "AR_P_Proto_P_DstIP", "N_IN_Conn_P_DstIP",
    "N_IN_Conn_P_SrcIP", "AR_P_Proto_P_Sport", "AR_P_Proto_P_Dport",
    "Pkts_P_State_P_Protocol_P_DestIP", "Pkts_P_State_P_Protocol_P_SrcIP", "attack",
    "category", "subcategory",
]


def lire_nsl(chemin):
    premiere = open(chemin, encoding="utf-8", errors="ignore").readline()
    if premiere.lower().startswith("duration"):
        df = pd.read_csv(chemin)
        df.columns = COLS_NSL + ["label"] + (["difficulty"] if df.shape[1] == 43 else [])
    else:
        df = pd.read_csv(chemin, header=None)
        df.columns = COLS_NSL + ["label"] + (["difficulty"] if df.shape[1] == 43 else [])
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    inconnus = set(df["label"]) - set(FAMILLES_NSL)
    if inconnus:
        raise ValueError(f"Étiquettes NSL-KDD non rangées : {inconnus}")
    df["categorie"] = df["label"].map(FAMILLES_NSL)
    return df


def charger_nslkdd():
    tr = lire_nsl(trouver(r"KDDTrain\+\.(txt|csv)"))
    te = lire_nsl(trouver(r"KDDTest\+\.(txt|csv)"))
    cat = ["protocol_type", "service", "flag"]
    return tr, te, COLS_NSL, cat, "categorie", tr["categorie"] != "normal", te["categorie"] != "normal"


def lire_tableau(chemin):
    return pd.read_parquet(chemin) if chemin.lower().endswith(".parquet") else pd.read_csv(chemin)


def charger_unsw():
    tr = lire_tableau(trouver(r"UNSW_NB15_training-set\.(csv|parquet)"))
    te = lire_tableau(trouver(r"UNSW_NB15_testing-set\.(csv|parquet)"))
    if len(tr) < len(te):
        # Erreur connue de certaines copies : les deux noms de fichiers sont inversés.
        # Le découpage officiel compte 175 341 lignes d'entraînement et 82 332 de test.
        print(f"[info] noms inversés ({len(tr)} lignes dans 'training', {len(te)} dans "
              "'testing') : on rétablit le découpage officiel")
        tr, te = te, tr
    for df in (tr, te):
        df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        df.loc[df["attack_cat"] == "", "attack_cat"] = "Normal"
        df["attack_cat"] = df["attack_cat"].replace({"Backdoors": "Backdoor"})
    cat = ["proto", "service", "state"]
    feats = [c for c in tr.columns if c not in ("id", "attack_cat", "label")]
    return tr, te, feats, cat, "attack_cat", tr["label"] == 1, te["label"] == 1


def lire_botiot(chemin, colonnes):
    premiere = open(chemin, encoding="utf-8", errors="ignore").readline()
    if "pkSeqID" in premiere:
        df = pd.read_csv(chemin, usecols=lambda c: c.strip('"') in colonnes, low_memory=False)
        df.columns = [c.strip('"') for c in df.columns]
    else:
        df = pd.read_csv(chemin, header=None, names=COLS_BOTIOT_COMPLET, low_memory=False)
        df = df[colonnes]
    return df


def charger_botiot():
    colonnes = BOTIOT_10 + ["proto", "attack", "category"]
    f_tr = trouver_tous(r"UNSW_2018_IoT_Botnet_Final_10_best_Training\.csv")
    f_te = trouver_tous(r"UNSW_2018_IoT_Botnet_Final_10_best_Testing\.csv")
    if f_tr and f_te:
        print("Bot-IoT : découpage officiel 10 meilleures caractéristiques")
        tr, te = lire_botiot(f_tr[0], colonnes), lire_botiot(f_te[0], colonnes)
    else:
        f5 = trouver_tous(r"UNSW_2018_IoT_Botnet_Full5pc_\d\.csv")
        if not f5:
            raise FileNotFoundError("Aucun fichier Bot-IoT 5 % trouvé")
        print("Bot-IoT : fichiers 5 % complets, découpage stratifié 80/20 (graine 42), "
              "comme le découpage officiel")
        df = pd.concat([lire_botiot(f, colonnes) for f in f5], ignore_index=True)
        tr, te = train_test_split(df, test_size=0.2, stratify=df["category"], random_state=42)
    for d in (tr, te):
        d["category"] = d["category"].astype(str).str.strip()
    cat = ["proto"]
    return (tr, te, BOTIOT_10 + cat, cat, "category",
            tr["attack"].astype(int) == 1, te["attack"].astype(int) == 1)


CHARGEURS = {"nslkdd": charger_nslkdd, "unsw": charger_unsw, "botiot": charger_botiot}
t0 = time.time()
train, test, FEATS, CAT, COL_MULTI, attaque_tr, attaque_te = CHARGEURS[JEU]()
print(f"{JEU} : {len(train)} lignes d'entraînement, {len(test)} de test, "
      f"{len(FEATS)} caractéristiques ({time.time() - t0:.0f} s)")

# %% [markdown]
# ## 2. Les deux tâches et le déséquilibre
#
# - **binaire** : `normal` contre `attaque` ;
# - **multiclasse** : la catégorie de trafic.
#
# Le **ratio de déséquilibre** (IR) est l'effectif de la classe la plus fréquente divisé par
# celui de la plus rare, calculé ici sur l'entraînement.

# %%
NORMAL_MULTI = {"nslkdd": "normal", "unsw": "Normal", "botiot": "Normal"}[JEU]
TACHES = {
    "binaire": (np.where(attaque_tr, "attaque", "normal"),
                np.where(attaque_te, "attaque", "normal"), "normal"),
    "multiclasse": (train[COL_MULTI].to_numpy(), test[COL_MULTI].to_numpy(), NORMAL_MULTI),
}

lignes = []
for tache, (ytr, yte, _) in TACHES.items():
    for nom, y in (("entrainement", ytr), ("test", yte)):
        for classe, n in pd.Series(y).value_counts().items():
            lignes.append({"jeu": JEU, "tache": tache, "partie": nom, "classe": classe,
                           "effectif": int(n), "part": n / len(y)})
distribution = pd.DataFrame(lignes)
distribution.to_csv(os.path.join(SORTIE, "distribution.csv"), index=False)
for tache in TACHES:
    d = distribution[(distribution.tache == tache) & (distribution.partie == "entrainement")]
    print(f"{tache} : IR = {d.effectif.max() / d.effectif.min():,.0f}".replace(",", " "))
distribution.pivot_table(index=["tache", "classe"], columns="partie", values="effectif")

# %% [markdown]
# ## 3. Prétraitement
#
# - les caractéristiques **catégorielles** (protocole, service, état…) sont transformées en
#   colonnes 0/1, une par valeur (encodage *one-hot*) ; une valeur jamais vue à
#   l'entraînement donne une ligne de zéros ;
# - les caractéristiques **numériques** sont centrées et réduites (moyenne 0, écart type 1),
#   ce dont LinearSVC a besoin pour que toutes les caractéristiques pèsent à la même échelle ;
# - ces deux transformations sont **apprises sur l'entraînement seulement**, puis appliquées
#   au test.
#
# Limite connue : SMOTE interpole aussi les colonnes 0/1, ce qui produit des valeurs
# intermédiaires (0,3 « TCP »). C'est la pratique la plus courante dans les articles du
# domaine ; la variante SMOTE-NC, qui traite à part les catégorielles, serait beaucoup plus lente.

# %%
def nettoyer(df):
    df = df[FEATS].copy()
    for c in FEATS:
        if c in CAT:
            df[c] = df[c].astype(str).str.strip()
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    num = [c for c in FEATS if c not in CAT]
    df[num] = df[num].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CAT),
    ("num", StandardScaler(), [c for c in FEATS if c not in CAT]),
])
Xtr = prep.fit_transform(nettoyer(train)).astype(np.float32)
Xte = prep.transform(nettoyer(test)).astype(np.float32)
print("Matrice d'entraînement :", Xtr.shape, "| test :", Xte.shape)

if MODE == "reglage_c":
    # Jeu de validation : 20 % de l'entraînement, proportions de chaque catégorie gardées.
    # Le prétraitement du réglage est appris sur les 80 % restants seulement, pour que la
    # validation reste aussi « neuve » pour le modèle que le test.
    idx_a, idx_v = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42,
                                    stratify=TACHES["multiclasse"][0])
    prep_v = clone(prep)
    Xa = prep_v.fit_transform(nettoyer(train.iloc[idx_a])).astype(np.float32)
    Xv = prep_v.transform(nettoyer(train.iloc[idx_v])).astype(np.float32)
    print("Réglage : entraînement", Xa.shape, "| validation", Xv.shape)
del train, test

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
def evaluer(yte, ypred, classes, normal):
    p, r, f, s = precision_recall_fscore_support(yte, ypred, labels=classes, zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yte, ypred, labels=classes,
                                                    average="weighted", zero_division=0)
    est_normal, pred_normal = (yte == normal), (ypred == normal)
    globales = {
        "accuracy": accuracy_score(yte, ypred),
        "precision_macro": p.mean(), "rappel_macro": r.mean(), "f1_macro": f.mean(),
        "precision_ponderee": pw, "rappel_pondere": rw, "f1_pondere": fw,
        # part du trafic normal signalé comme attaque (fausses alertes)
        "taux_fausses_alertes": float(np.mean(~pred_normal[est_normal])),
        # part des attaques signalées comme attaque, quelle que soit la catégorie choisie
        "taux_detection": float(np.mean(~pred_normal[~est_normal])),
    }
    par_classe = [{"classe": c, "precision": p[i], "rappel": r[i], "f1": f[i],
                   "support": int(s[i])} for i, c in enumerate(classes)]
    return globales, par_classe, confusion_matrix(yte, ypred, labels=classes).tolist()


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
