# %% [markdown]
# ## 0. Partie commune (notebooks/commun.py)
#
# Cette partie est partagée, mot pour mot, par le notebook des modèles classiques et par celui
# du réseau de neurones : mêmes fichiers, même découpage, même prétraitement, mêmes mesures.
# C'est ce qui rend leurs résultats comparables. Elle attend deux variables, fixées avant :
# `JEU` (le jeu de données), `DOSSIER_SORTIE` (où écrire), et `BESOIN_VALIDATION`.

# %%
import os, re, glob, json, time, warnings, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

RACINE = os.environ.get("RACINE_DONNEES", "/kaggle/input")
SORTIE = os.path.join(os.environ.get("RACINE_SORTIE", "/kaggle/working"), DOSSIER_SORTIE, JEU)
N_COEURS = os.cpu_count() or 1
os.makedirs(SORTIE, exist_ok=True)
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__)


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

if BESOIN_VALIDATION:
    # Jeu de validation : 20 % de l'entraînement, proportions de chaque catégorie gardées.
    # Un second prétraitement est appris sur les 80 % restants seulement, pour que la
    # validation reste aussi « neuve » pour le modèle que le test. Xte_a est le test passé par
    # ce second prétraitement : c'est lui qu'on utilise pour un modèle entraîné sur Xa.
    idx_a, idx_v = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42,
                                    stratify=TACHES["multiclasse"][0])
    prep_a = clone(prep)
    Xa = prep_a.fit_transform(nettoyer(train.iloc[idx_a])).astype(np.float32)
    Xv = prep_a.transform(nettoyer(train.iloc[idx_v])).astype(np.float32)
    Xte_a = prep_a.transform(nettoyer(test)).astype(np.float32)
    print("Validation : entraînement", Xa.shape, "| validation", Xv.shape)
del train, test

# %% [markdown]
# ## Mesures
#
# Les mêmes pour tous les modèles : exactitude ; précision, rappel et F1 en moyennes macro et
# pondérée ; par classe ; taux de fausses alertes (trafic normal signalé comme attaque) ; taux
# de détection (attaques signalées comme attaques, quelle que soit la catégorie choisie) ;
# matrice de confusion.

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
