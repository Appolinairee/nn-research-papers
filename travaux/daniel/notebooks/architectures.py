# %% [markdown]
# # Profondeur et architecture : les affirmations de l'article, contrôlées
#
# Projet scientifique S7, groupe 40. Suite de `reseau.py` (plan 2 × 2, 18/12).
#
# **La question.** L'article de Mulyanto et al. (2021) compare la Focal Loss (FL) à l'entropie
# croisée (CE) sur **deux architectures** (un réseau dense, DNN, et un réseau convolutif, CNN) et
# **trois profondeurs** chacune (« layer 1, 2, 3 »). Il en tire deux affirmations :
#
# 1. la FL fait mieux que la CE, jusqu'à 5 points d'exactitude sur Bot-IoT avec 3 couches ;
# 2. « FL-NIDS works best at a deep layer » : l'avantage de la FL grandit avec la profondeur.
#
# Chaque case de l'article repose sur **un seul entraînement**. Notre expérience du 18/12 a
# montré que, sur le DNN à 3 couches, le F1 macro varie jusqu'à 4,7 points d'une graine à
# l'autre. On refait donc la grille de l'article (2 architectures × 3 profondeurs) avec trois
# graines par case, pour savoir si l'écart FL − CE dépasse ce bruit, et s'il grandit avec la
# profondeur.
#
# **Trois fonctions de coût entraînées**, et une correction gratuite :
#
# | Variante | Ce qu'elle fait |
# |---|---|
# | `ce` | entropie croisée simple |
# | `focale` | Focal Loss de l'article (γ = 2, α = 0,25) |
# | `ce_ponderee` | CE dont chaque classe pèse en proportion inverse de sa taille |
# | `ce_ajustee` | **le modèle `ce` lui-même, sans nouvel entraînement** : au moment de décider, on retire à chaque score le logarithme de la part de sa classe dans l'entraînement |
#
# La dernière ligne teste une idée de la littérature (Menon et al., *Long-tail learning via logit
# adjustment*, ICLR 2021) : rééquilibrer pendant l'entraînement et corriger la décision après coup
# visent la même cible. Si `ce_ajustee` fait aussi bien que `ce_ponderee`, alors ce qui compte
# n'est pas la fonction de coût mais **le point de fonctionnement** choisi (combien de fausses
# alertes on accepte pour retrouver plus de classes rares), et ce choix ne coûte aucun
# entraînement.
#
# La fonction de coût J(w, b) et l'optimiseur Adam sont ceux de `reseau.py`, écrits à la main et
# vérifiés contre PyTorch au début du notebook.

# %%
import os
JEU = "nslkdd"             # nslkdd, unsw ou botiot (fixé par outils/construire_notebooks.py)
MODE = "grille"            # grille : 6 réseaux ; nouveaute : dnn3 seul, attaques vues / jamais vues ;
                           # temoin : α de l'article sans γ (ce_alpha), binaire seulement ;
                           # dnn : grille réduite aux 3 DNN (Bot-IoT, où les CNN sont trop lents)
DOSSIER_SORTIE = {"grille": "architectures", "dnn": "architectures", "nouveaute": "nouveaute",
                  "temoin": "temoin_alpha"}[MODE]
BESOIN_VALIDATION = True   # l'arrêt anticipé a besoin d'un jeu de validation
GRAINES = [0, 1, 2]
ARCHITECTURES = {"grille": ["dnn1", "dnn2", "dnn3", "cnn1", "cnn2", "cnn3"],
                 "dnn": ["dnn1", "dnn2", "dnn3"], "nouveaute": ["dnn3"],
                 "temoin": ["dnn2", "dnn3"]}[MODE]
PERTES = ["ce", "focale", "ce_alpha"] if MODE == "temoin" else ["ce", "focale", "ce_ponderee"]
# ce_ajustee se calcule à partir de ce ; ce_alpha = poids α de l'article, γ = 0
TACHES_RETENUES = ["binaire"] if MODE == "temoin" else ["binaire", "multiclasse"]
GAMMA = 2.0                # valeur de l'article (et de Lin et al., 2017)
ALPHA_ARTICLE = 0.25       # valeur de l'article
TAILLE_LOT = 4096 if JEU == "botiot" else 1024  # mêmes réglages que reseau.py
TAUX = 1e-3                # taux d'apprentissage d'Adam
EPOCHS_MAX = int(os.environ.get("EPOCHS_MAX", 100))  # 100 sur Kaggle ; réduit pour un essai local
PATIENCE = 10              # arrêt si le F1 macro de validation ne progresse plus pendant 10 epochs
N_SUIVI = 100_000          # lignes d'entraînement tirées une fois pour suivre la CE d'entraînement

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# %% INCLURE commun.py

# %% [markdown]
# ## A. Les six réseaux
#
# **DNN** (tableau 2 de l'article) : des couches denses de 512, 256 et 128 neurones, activation
# ReLU, abandon (*dropout*) de 1 % après la deuxième et la troisième. « DNN k » garde les k
# premières couches. `dnn3` est exactement le réseau de `reseau.py`.
#
# **CNN** (tableau 3 de l'article) : les caractéristiques d'un flux sont lues comme une suite de
# nombres, sur laquelle glissent des filtres de largeur 3 (convolution 1D). Trois couches de
# convolution de 256, 128 et 64 filtres, activation ReLU ; un regroupement par 2 (*max pooling*,
# on garde le plus grand de deux voisins) après la deuxième et la troisième ; puis une couche
# dense de 128 neurones, un abandon de 20 % et la sortie. « CNN k » garde les k premières
# convolutions.
#
# Interprétation assumée : l'article ne dit pas exactement ce que contient « CNN layer 1 » ni
# s'il complète les bords de la suite. On complète les bords par des zéros (*padding*), pour que
# les trois profondeurs s'appliquent aussi à Bot-IoT, qui n'a que 16 colonnes.

# %%
APPAREIL = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Calcul sur :", APPAREIL, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


def construire_dnn(n_entrees, n_classes, profondeur):
    tailles = [512, 256, 128][:profondeur]
    couches, avant = [], n_entrees
    for i, t in enumerate(tailles):
        couches += [nn.Linear(avant, t), nn.ReLU()]
        if i >= 1:
            couches.append(nn.Dropout(0.01))
        avant = t
    couches.append(nn.Linear(avant, n_classes))
    return nn.Sequential(*couches)


class CNN(nn.Module):
    def __init__(self, n_entrees, n_classes, profondeur):
        super().__init__()
        filtres = [256, 128, 64][:profondeur]
        couches, canaux, longueur = [], 1, n_entrees
        for i, f in enumerate(filtres):
            couches += [nn.Conv1d(canaux, f, kernel_size=3, padding=1), nn.ReLU()]
            if i >= 1 and longueur >= 2:
                couches.append(nn.MaxPool1d(2))
                longueur //= 2
            canaux = f
        self.convolutions = nn.Sequential(*couches)
        self.tete = nn.Sequential(nn.Flatten(), nn.Linear(canaux * longueur, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.tete(self.convolutions(x.unsqueeze(1)))


def construire_reseau(n_entrees, n_classes, architecture="dnn3"):
    profondeur = int(architecture[-1])
    if architecture.startswith("dnn"):
        return construire_dnn(n_entrees, n_classes, profondeur)
    return CNN(n_entrees, n_classes, profondeur)


def nombre_parametres(modele):
    return sum(p.numel() for p in modele.parameters())


# %% [markdown]
# ## B. La fonction de coût J(w, b), écrite à la main (identique à `reseau.py`)
#
# J(w, b) = Σ_i a_y · (1 − p_t)^γ · (− log p_t) / Σ_i a_y, où p_t est la probabilité que le
# réseau donne à la vraie classe y de l'exemple i, et a_y le poids de cette classe.
#
# - γ = 0, poids égaux : CE ; γ = 0, poids rééquilibrés a_c = N / (K · N_c) : CE pondérée ;
# - γ = 2, α = 0,25 : Focal Loss de l'article. En multiclasse, un même α pour toutes les classes
#   se simplifie dans la division : il ne rééquilibre rien.

# %%
def cout_J(scores, y, poids_classes, gamma):
    log_p = torch.log_softmax(scores, dim=1)
    log_pt = log_p.gather(1, y[:, None]).squeeze(1)
    pt = log_pt.exp()
    a = poids_classes[y]
    pertes = -a * (1 - pt) ** gamma * log_pt
    return pertes.sum() / a.sum()


def poids_de_classe(nom_perte, classes, y_entier):
    K = len(classes)
    if nom_perte == "ce_ponderee":
        effectifs = np.bincount(y_entier, minlength=K).astype(np.float64)
        a = len(y_entier) / (K * np.maximum(effectifs, 1))
    elif nom_perte in ("focale", "ce_alpha") and set(classes) == {"attaque", "normal"}:
        a = np.array([ALPHA_ARTICLE if c == "attaque" else 1 - ALPHA_ARTICLE for c in classes])
    elif nom_perte in ("focale", "ce_alpha"):
        a = np.full(K, ALPHA_ARTICLE)
    else:
        a = np.ones(K)
    return torch.tensor(a, dtype=torch.float32, device=APPAREIL)


GAMMA_DE = {"ce": 0.0, "ce_ponderee": 0.0, "ce_alpha": 0.0, "focale": GAMMA}

# %% [markdown]
# ## C. L'optimiseur Adam, écrit à la main (identique à `reseau.py`)
#
# m ← β₁ m + (1 − β₁) g ; v ← β₂ v + (1 − β₂) g² ; m̂ = m / (1 − β₁ᵗ) ; v̂ = v / (1 − β₂ᵗ) ;
# θ ← θ − η m̂ / (√v̂ + ε), avec β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸.

# %%
class AdamMain:
    def __init__(self, parametres, taux=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parametres = list(parametres)
        self.taux, self.beta1, self.beta2, self.eps = taux, beta1, beta2, eps
        self.m = [torch.zeros_like(p) for p in self.parametres]
        self.v = [torch.zeros_like(p) for p in self.parametres]
        self.t = 0

    def remettre_a_zero(self):
        for p in self.parametres:
            p.grad = None

    @torch.no_grad()
    def pas(self):
        self.t += 1
        correction1 = 1 - self.beta1 ** self.t
        correction2 = 1 - self.beta2 ** self.t
        for p, m, v in zip(self.parametres, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            p.sub_(self.taux * (m / correction1) / ((v / correction2).sqrt() + self.eps))


# %% [markdown]
# ## D. Vérifications avant de lancer quoi que ce soit
#
# Mêmes contrôles que `reseau.py` (J contre PyTorch, Adam contre PyTorch), plus deux contrôles
# propres à ce notebook : chaque réseau donne bien une sortie par classe, et la correction après
# coup ne change rien quand toutes les classes ont la même part.

# %%
def verifier():
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(200, 5, generator=g)
    y = torch.randint(0, 5, (200,), generator=g)
    w = torch.rand(5, generator=g) * 10 + 0.1
    un = torch.ones(5)
    assert torch.allclose(cout_J(scores, y, un, 0.0), F.cross_entropy(scores, y), atol=1e-6)
    assert torch.allclose(cout_J(scores, y, w, 0.0), F.cross_entropy(scores, y, weight=w),
                          atol=1e-6)
    s = torch.log(torch.tensor([[0.9, 0.1]]))
    attendu = -(0.1 ** 2) * np.log(0.9)
    assert abs(cout_J(s, torch.tensor([0]), torch.ones(2), 2.0).item() - attendu) < 1e-7
    assert torch.allclose(cout_J(scores, y, un * 0.25, 2.0), cout_J(scores, y, un, 2.0))
    torch.manual_seed(1)
    r1 = construire_reseau(8, 3, "dnn3").double()
    r2 = copy.deepcopy(r1)
    r1.eval(); r2.eval()
    o1, o2 = AdamMain(r1.parameters(), 1e-2), torch.optim.Adam(r2.parameters(), lr=1e-2)
    X = torch.randn(64, 8, generator=g, dtype=torch.float64)
    yy = torch.randint(0, 3, (64,), generator=g)
    for _ in range(50):
        o1.remettre_a_zero(); F.cross_entropy(r1(X), yy).backward(); o1.pas()
        o2.zero_grad(); F.cross_entropy(r2(X), yy).backward(); o2.step()
    ecart = max((a - b).abs().max().item() for a, b in zip(r1.parameters(), r2.parameters()))
    assert ecart < 1e-10, ecart
    for n_entrees in (16, 122):
        for arch in ARCHITECTURES:
            sortie = construire_reseau(n_entrees, 5, arch)(torch.randn(4, n_entrees))
            assert sortie.shape == (4, 5), (arch, n_entrees, sortie.shape)
    parts_egales = torch.full((5,), 0.2)
    assert torch.equal((scores - parts_egales.log()).argmax(1), scores.argmax(1))
    print(f"Vérifications réussies (écart maximal Adam à la main / PyTorch : {ecart:.1e})")


verifier()

# %% [markdown]
# ## E. Entraînement avec arrêt anticipé
#
# Même procédure que `reseau.py` : apprentissage sur 80 % de l'entraînement, F1 macro de
# validation à chaque epoch, on garde la meilleure epoch, arrêt après 10 epochs sans progrès,
# une seule mesure sur le test.
#
# Un écart avec `reseau.py`, pour tenir le budget de calcul des CNN : la CE d'entraînement
# suivie à chaque epoch (courbes de surapprentissage) est mesurée sur 100 000 lignes tirées une
# fois, au lieu de tout l'entraînement.
#
# **La correction après coup (`ce_ajustee`).** Pour chaque modèle `ce`, on garde ses scores sur
# le test et on décide par argmax(score_c − log π_c), où π_c est la part de la classe c dans
# l'entraînement. Une classe rare (π_c petit) reçoit un bonus, une classe fréquente un malus.

# %%
def vers_tenseur(X):
    return torch.tensor(X, dtype=torch.float32, device=APPAREIL)


@torch.no_grad()
def predire(modele, X_t, taille):
    modele.eval()
    return torch.cat([modele(X_t[i:i + taille]) for i in range(0, len(X_t), taille)])


def taille_prediction(architecture, n_entrees):
    # Les convolutions gardent 256 valeurs par colonne : on prédit par plus petits paquets.
    return 65536 if architecture.startswith("dnn") else max(1024, 2 ** 26 // (256 * n_entrees))


def entrainer_reseau(Xa_t, ya_t, Xv_t, yv_t, n_classes, poids, gamma, graine, architecture,
                     idx_suivi):
    torch.manual_seed(graine)
    modele = construire_reseau(Xa_t.shape[1], n_classes, architecture).to(APPAREIL)
    taille = taille_prediction(architecture, Xa_t.shape[1])
    opt = AdamMain(modele.parameters(), TAUX)
    generateur = torch.Generator(device=APPAREIL).manual_seed(graine)
    yv_np = yv_t.cpu().numpy()
    meilleur_f1, meilleur_etat, meilleure_epoch, sans_progres = -1.0, None, 0, 0
    historique, n = [], len(Xa_t)
    t = time.time()
    for epoch in range(1, EPOCHS_MAX + 1):
        modele.train()
        ordre = torch.randperm(n, device=APPAREIL, generator=generateur)
        somme = torch.zeros((), device=APPAREIL)
        for i in range(0, n, TAILLE_LOT):
            idx = ordre[i:i + TAILLE_LOT]
            J = cout_J(modele(Xa_t[idx]), ya_t[idx], poids, gamma)
            opt.remettre_a_zero()
            J.backward()
            opt.pas()
            somme += J.detach() * len(idx)
        scores_v = predire(modele, Xv_t, taille)
        f1_v = precision_recall_fscore_support(yv_np, scores_v.argmax(1).cpu().numpy(),
                                               labels=list(range(n_classes)), average="macro",
                                               zero_division=0)[2]
        historique.append({
            "epoch": epoch, "J_entrainement": (somme / n).item(),
            "ce_entrainement": F.cross_entropy(predire(modele, Xa_t[idx_suivi], taille),
                                               ya_t[idx_suivi]).item(),
            "ce_validation": F.cross_entropy(scores_v, yv_t).item(), "f1_macro_validation": f1_v})
        if f1_v > meilleur_f1 + 1e-4:
            meilleur_f1, meilleure_epoch, sans_progres = f1_v, epoch, 0
            meilleur_etat = copy.deepcopy(modele.state_dict())
        else:
            sans_progres += 1
            if sans_progres >= PATIENCE:
                break
    modele.load_state_dict(meilleur_etat)
    return modele, historique, meilleure_epoch, epoch, time.time() - t, meilleur_f1, taille


F_GLOBAL = os.path.join(SORTIE, "resultats.csv")
F_CLASSES = os.path.join(SORTIE, "par_classe.csv")
F_MATRICES = os.path.join(SORTIE, "matrices.json")
F_HISTO = os.path.join(SORTIE, "historiques.json")
res_global, res_classes, matrices, historiques = [], [], {}, {}
predictions = {}   # mode nouveaute : prédictions sur le test, par (tâche, variante, graine)


def enregistrer():
    pd.DataFrame(res_global).to_csv(F_GLOBAL, index=False)
    pd.DataFrame(res_classes).to_csv(F_CLASSES, index=False)
    for chemin, objet in ((F_MATRICES, matrices), (F_HISTO, historiques)):
        with open(chemin, "w", encoding="utf-8") as fh:
            json.dump(objet, fh)


def noter(cle, ypred, classes, yte, normal, infos):
    globales, par_classe, cm = evaluer(yte, ypred, classes, normal)
    res_global.append({**cle, **globales, **infos})
    res_classes.extend({**cle, **ligne} for ligne in par_classe)
    matrices["|".join(str(cle[k]) for k in ("tache", "modele", "variante", "graine"))] = {
        "classes": classes, "matrice": cm}
    return globales


Xa_t, Xv_t, Xte_t = vers_tenseur(Xa), vers_tenseur(Xv), vers_tenseur(Xte_a)
idx_suivi = torch.tensor(np.random.default_rng(0).choice(len(Xa), min(N_SUIVI, len(Xa)),
                                                         replace=False), device=APPAREIL)
for tache, (ytr, yte, normal) in TACHES.items():
    if tache not in TACHES_RETENUES:
        continue
    classes = sorted(set(ytr) | set(yte))
    code = {c: i for i, c in enumerate(classes)}
    ya = np.array([code[c] for c in ytr[idx_a]])
    yv = np.array([code[c] for c in ytr[idx_v]])
    ya_t = torch.tensor(ya, device=APPAREIL)
    yv_t = torch.tensor(yv, device=APPAREIL)
    log_parts = torch.tensor(np.log(np.maximum(np.bincount(ya, minlength=len(classes)), 1)
                                    / len(ya)), dtype=torch.float32, device=APPAREIL)
    for architecture in ARCHITECTURES:
        for nom_perte in PERTES:
            poids = poids_de_classe(nom_perte, classes, ya)
            for graine in GRAINES:
                modele, histo, ep_retenue, ep_faites, duree, f1_v, taille = entrainer_reseau(
                    Xa_t, ya_t, Xv_t, yv_t, len(classes), poids, GAMMA_DE[nom_perte], graine,
                    architecture, idx_suivi)
                scores_te = predire(modele, Xte_t, taille)
                infos = {"n_entrainement": len(ya), "n_parametres": nombre_parametres(modele),
                         "epoch_retenue": ep_retenue, "epochs_faites": ep_faites,
                         "f1_macro_validation": f1_v, "temps_entrainement_s": round(duree, 1)}
                cle = {"jeu": JEU, "tache": tache, "modele": architecture,
                       "variante": nom_perte, "graine": graine}
                ypred = np.array(classes)[scores_te.argmax(1).cpu().numpy()]
                if MODE == "nouveaute":
                    predictions[(tache, nom_perte, graine)] = ypred
                gl = noter(cle, ypred, classes, yte, normal, infos)
                historiques[f"{tache}|{architecture}|{nom_perte}|{graine}"] = histo
                ligne = (f"{tache:11s} {architecture} {nom_perte:12s} graine={graine} | epoch "
                         f"{ep_retenue}/{ep_faites} | F1 macro test={gl['f1_macro']:.4f} "
                         f"fausses alertes={gl['taux_fausses_alertes']:.4f}")
                if nom_perte == "ce":
                    ypred_aj = np.array(classes)[(scores_te - log_parts).argmax(1).cpu().numpy()]
                    if MODE == "nouveaute":
                        predictions[(tache, "ce_ajustee", graine)] = ypred_aj
                    gl_aj = noter({**cle, "variante": "ce_ajustee"}, ypred_aj, classes, yte,
                                  normal, {**infos, "temps_entrainement_s": 0.0})
                    ligne += f" | ajustée : F1={gl_aj['f1_macro']:.4f}"
                enregistrer()
                print(ligne + f" | {duree:.0f} s")
                del modele, scores_te
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

# %% [markdown]
# ## F. Résumé
#
# Moyenne et écart type des trois graines, pour chaque architecture et chaque variante.

# %%
g = pd.DataFrame(res_global)
cols = ["accuracy", "precision_macro", "rappel_macro", "f1_macro", "taux_fausses_alertes",
        "taux_detection"]
resume = g.groupby(["tache", "modele", "variante"])[cols].agg(["mean", "std"]).round(4)
resume.to_csv(os.path.join(SORTIE, "resume.csv"))
resume

# %% [markdown]
# ## G. Mode `nouveaute` (NSL-KDD seulement) : attaques vues et jamais vues
#
# Le test de NSL-KDD contient des types d'attaques absents de l'entraînement (par exemple
# `mscan`, `apache2`, `snmpguess`). Un camarade du groupe a montré qu'un arbre de décision les
# range presque toujours dans « normal ». Ici, pour chaque variante du réseau, on sépare le
# test en deux : les attaques d'un type **vu** à l'entraînement, et celles d'un type **jamais
# vu**. On mesure deux choses par famille :
#
# - le **rappel exact** : part des attaques rangées dans la bonne famille ;
# - la **détection** : part des attaques signalées comme attaque, quelle que soit la famille.
#
# Si la Focal Loss ou le rééquilibrage aidaient vraiment les cas difficiles, ils devraient
# améliorer surtout la colonne « jamais vu ».

# %%
if MODE == "nouveaute":
    types_tr = set(lire_nsl(trouver(r"KDDTrain\+\.(txt|csv)"))["label"])
    te_brut = lire_nsl(trouver(r"KDDTest\+\.(txt|csv)"))
    vu = te_brut["label"].isin(types_tr).to_numpy()
    famille = te_brut["categorie"].to_numpy()
    est_attaque = famille != "normal"
    lignes = []
    for (tache, variante, graine), ypred in predictions.items():
        for fam in sorted(set(famille[est_attaque])):
            for statut, masque in (("vu", vu), ("jamais vu", ~vu)):
                m = masque & (famille == fam)
                if m.sum() == 0:
                    continue
                detecte = ypred[m] != "normal"
                exact = (ypred[m] == fam).mean() if tache == "multiclasse" else np.nan
                lignes.append({"tache": tache, "variante": variante, "graine": graine,
                               "famille": fam, "statut": statut, "effectif": int(m.sum()),
                               "rappel_exact": exact, "detection": detecte.mean()})
    nouveaute = pd.DataFrame(lignes)
    nouveaute.to_csv(os.path.join(SORTIE, "nouveaute.csv"), index=False)
    print("Attaques du test :", int(est_attaque.sum()), "dont jamais vues :",
          int((est_attaque & ~vu).sum()))
    display_ = (nouveaute.groupby(["tache", "variante", "statut"])[["rappel_exact", "detection"]]
                .mean().round(3))
    print(display_)

# %%
with open(os.path.join(SORTIE, "environnement.json"), "w", encoding="utf-8") as fh:
    json.dump({"jeu": JEU, "python": platform.python_version(), "torch": torch.__version__,
               "scikit_learn": sklearn.__version__, "appareil": str(APPAREIL),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "taille_lot": TAILLE_LOT, "taux": TAUX, "epochs_max": EPOCHS_MAX,
               "patience": PATIENCE, "gamma": GAMMA, "alpha_article": ALPHA_ARTICLE,
               "architectures": ARCHITECTURES, "duree_totale_s": round(time.time() - t0)},
              fh, indent=2)
print("Terminé en", round((time.time() - t0) / 60, 1), "min. Fichiers dans", SORTIE)
