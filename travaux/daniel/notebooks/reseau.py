# %% [markdown]
# # Réseau de neurones : CE, CE pondérée, Focal Loss
#
# Projet scientifique S7, groupe 40. Expérience qui manque à l'article de Mulyanto et al. (2021).
#
# **La question.** La Focal Loss de l'article diffère de l'entropie croisée (CE) par deux
# ingrédients :
#
# - **γ**, le facteur de modulation `(1 - p_t)^γ`, qui réduit le poids des exemples déjà bien
#   classés (p_t proche de 1) pour concentrer l'apprentissage sur les exemples difficiles ;
# - **α**, un poids par classe.
#
# Dans l'article, α = 0,25 : en binaire, il donne 0,25 aux attaques et 0,75 au trafic normal ;
# en multiclasse, c'est un même nombre pour toutes les classes, qui ne rééquilibre rien. La
# Focal Loss de l'article teste donc surtout γ, et l'article ne la compare jamais à une CE
# pondérée selon la taille des classes. On sépare les deux ingrédients par un plan 2 × 2 :
#
# | | γ = 0 | γ = 2 |
# |---|---|---|
# | poids de l'article (pas de rééquilibrage) | `ce` | `focale` |
# | poids inversement proportionnels à la taille des classes | `ce_ponderee` | `focale_ponderee` |
#
# Même réseau, mêmes données, même optimiseur, trois graines pour chaque case : seule la
# fonction de coût change (ablation contrôlée).
#
# **Ce qui est écrit à la main**, et vérifié contre PyTorch au début du notebook : la fonction de
# coût J(w, b) sous ses quatre formes, et l'optimiseur Adam. Seul le calcul des gradients est
# confié à PyTorch (dérivation automatique, *autograd*).

# %%
import os
JEU = "nslkdd"             # nslkdd, unsw ou botiot (fixé par outils/construire_notebooks.py)
DOSSIER_SORTIE = "reseau"
BESOIN_VALIDATION = True   # l'arrêt anticipé a besoin d'un jeu de validation
GRAINES = [0, 1, 2]
PERTES = ["ce", "ce_ponderee", "focale", "focale_ponderee"]
GAMMA = 2.0                # valeur de l'article (et de Lin et al., 2017)
ALPHA_ARTICLE = 0.25       # valeur de l'article
TAILLE_LOT = 4096 if JEU == "botiot" else 1024  # Bot-IoT : 2,3 millions de lignes
TAUX = 1e-3                # taux d'apprentissage d'Adam
EPOCHS_MAX = int(os.environ.get("EPOCHS_MAX", 100))  # 100 sur Kaggle ; réduit pour un essai local
PATIENCE = 10              # arrêt si le F1 macro de validation ne progresse plus pendant 10 epochs

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# %% INCLURE commun.py

# %% [markdown]
# ## A. Le réseau
#
# Architecture de l'article (tableau 2, DNN) : trois couches denses de 512, 256 et 128 neurones,
# activation ReLU, abandon (*dropout*) de 1 % après les deux dernières, puis une couche de sortie
# d'un neurone par classe. La sortie passe par un softmax, qui transforme les scores en
# probabilités. En binaire, l'article utilise une seule sortie sigmoïde ; deux sorties softmax
# donnent le même modèle, et le code reste identique pour les deux tâches.
#
# Écarts assumés avec l'article : lots de 1 024 exemples (4 096 pour Bot-IoT, 2,3 millions de
# lignes) au lieu de 64, et taux de 10⁻³ sans décroissance, pour tenir dans le budget de calcul.
# La comparaison se fait entre fonctions de coût sur un même jeu, avec les mêmes réglages ;
# 100 epochs au plus au lieu de 250, avec arrêt anticipé après 10 epochs sans progrès au lieu de
# 25. Une epoch est un passage complet sur les données d'entraînement.

# %%
APPAREIL = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Calcul sur :", APPAREIL, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


def construire_reseau(n_entrees, n_classes):
    return nn.Sequential(
        nn.Linear(n_entrees, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.01),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.01),
        nn.Linear(128, n_classes),
    )


# %% [markdown]
# ## B. La fonction de coût J(w, b), écrite à la main
#
# Le réseau, de paramètres w (poids) et b (biais), donne pour chaque exemple i une probabilité
# p_i,c par classe c. On note p_t = p_i,y la probabilité donnée à la **vraie** classe y de
# l'exemple. Sur un lot de N exemples :
#
# J(w, b) = Σ_i a_y · (1 − p_t)^γ · (− log p_t) / Σ_i a_y
#
# - `− log p_t` est l'entropie croisée : nulle si le modèle donne 1 à la vraie classe, très
#   grande s'il lui donne presque 0 ;
# - `(1 − p_t)^γ` est la modulation de la Focal Loss : avec γ = 2, un exemple classé à
#   p_t = 0,9 pèse (0,1)² = 0,01 fois son poids d'origine, un exemple mal classé presque 1 ;
# - `a_y` est le poids de la classe y. On divise par la somme des poids du lot, comme le fait
#   PyTorch pour la CE pondérée : J reste une moyenne.
#
# Les quatre formes : γ = 0 et poids de l'article → CE ; γ = 0 et poids rééquilibrés → CE
# pondérée ; γ = 2 et poids de l'article → Focal Loss de l'article ; γ = 2 et poids
# rééquilibrés → Focal Loss pondérée.
#
# On calcule log p_t par `log_softmax`, qui évite de prendre le logarithme d'un nombre arrondi à 0.

# %%
def cout_J(scores, y, poids_classes, gamma):
    """J(w, b) moyen sur un lot. scores : sorties du réseau avant softmax (N × K) ;
    y : vraies classes (N) ; poids_classes : a_c pour chaque classe (K) ; gamma : γ."""
    log_p = torch.log_softmax(scores, dim=1)          # log des probabilités de chaque classe
    log_pt = log_p.gather(1, y[:, None]).squeeze(1)   # log de la probabilité de la vraie classe
    pt = log_pt.exp()
    a = poids_classes[y]
    pertes = -a * (1 - pt) ** gamma * log_pt
    return pertes.sum() / a.sum()


def poids_de_classe(nom_perte, classes, y_entier):
    """Vecteur a_c selon la variante. Rééquilibré : a_c = N / (K · N_c), comme `balanced`."""
    K = len(classes)
    if nom_perte in ("ce_ponderee", "focale_ponderee"):
        effectifs = np.bincount(y_entier, minlength=K).astype(np.float64)
        a = len(y_entier) / (K * np.maximum(effectifs, 1))
    elif nom_perte == "focale" and set(classes) == {"attaque", "normal"}:
        # article, binaire : α pour la classe positive (attaque), 1 − α pour l'autre
        a = np.array([ALPHA_ARTICLE if c == "attaque" else 1 - ALPHA_ARTICLE for c in classes])
    elif nom_perte == "focale":
        a = np.full(K, ALPHA_ARTICLE)  # article, multiclasse : même α pour toutes les classes
    else:
        a = np.ones(K)
    return torch.tensor(a, dtype=torch.float32, device=APPAREIL)


GAMMA_DE = {"ce": 0.0, "ce_ponderee": 0.0, "focale": GAMMA, "focale_ponderee": GAMMA}

# %% [markdown]
# ## C. L'optimiseur Adam, écrit à la main
#
# La descente de gradient met à jour chaque paramètre θ (un poids ou un biais) dans la direction
# qui fait baisser J : θ ← θ − η · ∂J/∂θ, où η est le taux d'apprentissage. Adam ajoute deux
# mémoires, recalculées à chaque pas t :
#
# - m, la moyenne glissante des gradients (l'élan : on garde la direction des pas précédents) ;
#   m ← β₁ · m + (1 − β₁) · g ;
# - v, la moyenne glissante des gradients au carré (l'ampleur habituelle du gradient) ;
#   v ← β₂ · v + (1 − β₂) · g² ;
# - au début, m et v partent de 0 et sont trop petits : on les corrige,
#   m̂ = m / (1 − β₁ᵗ) et v̂ = v / (1 − β₂ᵗ) ;
# - mise à jour : θ ← θ − η · m̂ / (√v̂ + ε).
#
# Diviser par √v̂ donne à chaque paramètre un pas d'ampleur comparable, que son gradient soit
# habituellement grand ou petit. Réglages usuels : β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸.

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
            m_chapeau = m / correction1
            v_chapeau = v / correction2
            p.sub_(self.taux * m_chapeau / (v_chapeau.sqrt() + self.eps))


# %% [markdown]
# ## D. Vérifications avant de lancer quoi que ce soit
#
# Chaque morceau écrit à la main est comparé à la version de PyTorch, sur des données tirées au
# hasard. Si une vérification échoue, le notebook s'arrête ici.

# %%
def verifier():
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(200, 5, generator=g)
    y = torch.randint(0, 5, (200,), generator=g)
    w = torch.rand(5, generator=g) * 10 + 0.1
    un = torch.ones(5)
    # 1. γ = 0, poids égaux : J = CE de PyTorch
    assert torch.allclose(cout_J(scores, y, un, 0.0), F.cross_entropy(scores, y), atol=1e-6)
    # 2. γ = 0, poids w : J = CE pondérée de PyTorch
    assert torch.allclose(cout_J(scores, y, w, 0.0), F.cross_entropy(scores, y, weight=w),
                          atol=1e-6)
    # 3. Focal Loss sur un cas calculable à la main : un exemple, p_t = 0,9, γ = 2
    s = torch.log(torch.tensor([[0.9, 0.1]]))
    attendu = -(0.1 ** 2) * np.log(0.9)
    assert abs(cout_J(s, torch.tensor([0]), torch.ones(2), 2.0).item() - attendu) < 1e-7
    # 4. un même α pour toutes les classes ne change rien (il se simplifie)
    assert torch.allclose(cout_J(scores, y, un * 0.25, 2.0), cout_J(scores, y, un, 2.0))
    # 5. Adam à la main = Adam de PyTorch, sur 50 pas d'un même petit réseau. En double
    #    précision : les deux versions font la même formule dans un ordre un peu différent, et
    #    en simple précision les arrondis s'accumulent (écart d'environ 5e-5 après 50 pas).
    torch.manual_seed(1)
    r1 = construire_reseau(8, 3).double()
    r2 = copy.deepcopy(r1)
    r1.eval(); r2.eval()  # sans dropout, pour que les deux suivent exactement le même calcul
    o1, o2 = AdamMain(r1.parameters(), 1e-2), torch.optim.Adam(r2.parameters(), lr=1e-2)
    X = torch.randn(64, 8, generator=g, dtype=torch.float64)
    yy = torch.randint(0, 3, (64,), generator=g)
    for _ in range(50):
        o1.remettre_a_zero(); F.cross_entropy(r1(X), yy).backward(); o1.pas()
        o2.zero_grad(); F.cross_entropy(r2(X), yy).backward(); o2.step()
    ecart = max((a - b).abs().max().item() for a, b in zip(r1.parameters(), r2.parameters()))
    assert ecart < 1e-10, ecart
    print(f"Vérifications réussies (écart maximal Adam à la main / PyTorch : {ecart:.1e})")


verifier()

# %% [markdown]
# ## E. Entraînement avec arrêt anticipé
#
# Pour chaque tâche, chaque fonction de coût et chaque graine :
#
# 1. le réseau s'entraîne sur 80 % de l'entraînement (`Xa`), par lots tirés dans un ordre
#    aléatoire à chaque epoch ;
# 2. à la fin de chaque epoch, on mesure le F1 macro sur la validation (`Xv`) ; on garde les
#    paramètres de la meilleure epoch, et on s'arrête après 10 epochs sans progrès ;
# 3. le réseau retenu est mesuré **une seule fois** sur le test (`Xte_a`).
#
# **Surapprentissage.** À chaque epoch, on enregistre aussi la CE simple (non pondérée) sur
# l'entraînement et sur la validation, pour toutes les variantes : si la première continue de
# baisser pendant que la seconde remonte, le réseau apprend l'entraînement par cœur. Ces courbes
# sont dans `historiques.json`.

# %%
def vers_tenseur(X):
    return torch.tensor(X, dtype=torch.float32, device=APPAREIL)


@torch.no_grad()
def predire(modele, X_t, taille=65536):
    modele.eval()
    return torch.cat([modele(X_t[i:i + taille]) for i in range(0, len(X_t), taille)])


def entrainer_reseau(Xa_t, ya_t, Xv_t, yv_t, n_classes, poids, gamma, graine):
    torch.manual_seed(graine)
    modele = construire_reseau(Xa_t.shape[1], n_classes).to(APPAREIL)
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
        scores_v = predire(modele, Xv_t)
        f1_v = precision_recall_fscore_support(yv_np, scores_v.argmax(1).cpu().numpy(),
                                               labels=list(range(n_classes)), average="macro",
                                               zero_division=0)[2]
        historique.append({
            "epoch": epoch, "J_entrainement": (somme / n).item(),
            "ce_entrainement": F.cross_entropy(predire(modele, Xa_t), ya_t).item(),
            "ce_validation": F.cross_entropy(scores_v, yv_t).item(), "f1_macro_validation": f1_v})
        if f1_v > meilleur_f1 + 1e-4:
            meilleur_f1, meilleure_epoch, sans_progres = f1_v, epoch, 0
            meilleur_etat = copy.deepcopy(modele.state_dict())
        else:
            sans_progres += 1
            if sans_progres >= PATIENCE:
                break
    modele.load_state_dict(meilleur_etat)
    return modele, historique, meilleure_epoch, epoch, time.time() - t


F_GLOBAL = os.path.join(SORTIE, "resultats.csv")
F_CLASSES = os.path.join(SORTIE, "par_classe.csv")
F_MATRICES = os.path.join(SORTIE, "matrices.json")
F_HISTO = os.path.join(SORTIE, "historiques.json")
res_global, res_classes, matrices, historiques = [], [], {}, {}


def enregistrer():
    pd.DataFrame(res_global).to_csv(F_GLOBAL, index=False)
    pd.DataFrame(res_classes).to_csv(F_CLASSES, index=False)
    for chemin, objet in ((F_MATRICES, matrices), (F_HISTO, historiques)):
        with open(chemin, "w", encoding="utf-8") as fh:
            json.dump(objet, fh)


Xa_t, Xv_t, Xte_t = vers_tenseur(Xa), vers_tenseur(Xv), vers_tenseur(Xte_a)
for tache, (ytr, yte, normal) in TACHES.items():
    classes = sorted(set(ytr) | set(yte))
    code = {c: i for i, c in enumerate(classes)}
    ya = np.array([code[c] for c in ytr[idx_a]])
    yv = np.array([code[c] for c in ytr[idx_v]])
    ya_t = torch.tensor(ya, device=APPAREIL)
    yv_t = torch.tensor(yv, device=APPAREIL)
    for nom_perte in PERTES:
        poids = poids_de_classe(nom_perte, classes, ya)
        for graine in GRAINES:
            modele, histo, ep_retenue, ep_faites, duree = entrainer_reseau(
                Xa_t, ya_t, Xv_t, yv_t, len(classes), poids, GAMMA_DE[nom_perte], graine)
            ypred = np.array(classes)[predire(modele, Xte_t).argmax(1).cpu().numpy()]
            globales, par_classe, cm = evaluer(yte, ypred, classes, normal)
            cle = {"jeu": JEU, "tache": tache, "modele": "Reseau", "variante": nom_perte,
                   "graine": graine}
            res_global.append({**cle, **globales, "n_entrainement": len(ya),
                               "epoch_retenue": ep_retenue, "epochs_faites": ep_faites,
                               "temps_entrainement_s": round(duree, 1)})
            res_classes += [{**cle, **ligne} for ligne in par_classe]
            matrices[f"{tache}|Reseau|{nom_perte}|{graine}"] = {"classes": classes, "matrice": cm}
            historiques[f"{tache}|{nom_perte}|{graine}"] = histo
            enregistrer()
            print(f"{tache:11s} {nom_perte:16s} graine={graine} | epoch {ep_retenue}/{ep_faites} "
                  f"| F1 macro test={globales['f1_macro']:.4f} "
                  f"fausses alertes={globales['taux_fausses_alertes']:.4f} | {duree:.0f} s")
            del modele

# %% [markdown]
# ## F. Résumé
#
# Moyenne des trois graines. Le rappel par classe dit, pour chaque catégorie, quelle part des
# cas réels le réseau retrouve, selon la fonction de coût.

# %%
g = pd.DataFrame(res_global)
cols = ["accuracy", "precision_macro", "rappel_macro", "f1_macro", "taux_fausses_alertes",
        "taux_detection"]
resume = g.groupby(["tache", "variante"])[cols].agg(["mean", "std"]).round(4)
resume.to_csv(os.path.join(SORTIE, "resume.csv"))
resume

# %%
pc = pd.DataFrame(res_classes)
rappel_classes = (pc.groupby(["tache", "variante", "classe"])["rappel"].mean()
                  .unstack("classe").round(4))
rappel_classes.to_csv(os.path.join(SORTIE, "rappel_par_classe.csv"))
rappel_classes

# %%
with open(os.path.join(SORTIE, "environnement.json"), "w", encoding="utf-8") as fh:
    json.dump({"jeu": JEU, "python": platform.python_version(), "torch": torch.__version__,
               "scikit_learn": sklearn.__version__, "appareil": str(APPAREIL),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "taille_lot": TAILLE_LOT, "taux": TAUX, "epochs_max": EPOCHS_MAX,
               "patience": PATIENCE, "gamma": GAMMA, "alpha_article": ALPHA_ARTICLE,
               "duree_totale_s": round(time.time() - t0)}, fh, indent=2)
print("Terminé en", round((time.time() - t0) / 60, 1), "min. Fichiers dans", SORTIE)
