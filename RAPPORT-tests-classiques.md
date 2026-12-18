# Rapport : tests classiques LinearSVC et naïve Bayes

Projet scientifique S7, groupe 40. Part de Daniel dans le plan d'équipe du 3/11. Rapport du 18/12/2026.
Protocole détaillé : `PLAN-tests-classiques.md`. Tous les chiffres : `resultats/TABLEAUX.md` (valeurs en %, SMOTE en moyenne de 3 graines).

## 1. En bref

1. **La pondération et SMOTE aident les classes rares, mais pas partout, et toujours au prix d'autres erreurs.** Sur NSL-KDD, SMOTE fait passer le rappel de R2L de 3 % à 33,5 % avec LinearSVC ; les fausses alertes montent de 7,2 % à 9,3 %.
2. **Aucune variante ne gagne sur les trois jeux.** En F1 macro multiclasse avec LinearSVC, SMOTE gagne sur NSL-KDD (59,7 contre 55,4), la pondération sur UNSW-NB15 (40,0 contre 35,6 pour SMOTE), et les trois se valent sur Bot-IoT (48 à 50).
3. **Sur le naïve Bayes, la pondération ne fait presque rien.** Elle ne modifie que les a priori, et ce décalage est minuscule à côté du reste du calcul (vérifié, § 4.3). SMOTE, lui, change beaucoup le modèle.
4. **L'exactitude (part de prédictions justes) est trompeuse sur Bot-IoT** : elle vaut 100 % alors que le modèle rate 31,6 % du trafic normal, parce que ce trafic ne pèse que 0,013 % du jeu.
5. **Ces résultats répondent aux deux critiques que notre synthèse fait à l'article** : ils fournissent une référence pondérée et des rappels classe par classe (§ 5).

## 2. Ce qui a été fait

- **Deux modèles**, sans réglage d'hyperparamètres (valeurs par défaut) :
  - LinearSVC, un séparateur linéaire ;
  - naïve Bayes gaussien, qui modélise chaque caractéristique de chaque classe par une loi normale.
- **Trois variantes** :
  - standard ;
  - pondération : chaque classe pèse dans l'erreur en proportion inverse de sa taille ;
  - SMOTE : on fabrique des exemples synthétiques des classes rares, sur l'entraînement seulement, avec 3 graines.
- **Trois jeux de données, deux tâches** :
  - les jeux sont NSL-KDD, UNSW-NB15 et Bot-IoT (version 5 %, 10 meilleures caractéristiques plus le protocole) ;
  - les tâches sont le binaire (normal ou attaque) et le multiclasse (famille d'attaque).
- **60 entraînements** sur Kaggle (CPU) : NSL-KDD en 17 min, Bot-IoT en 75 min, UNSW-NB15 en 2 h 42.
- **Convergence** : 59 exécutions sur 60 ont convergé. L'exception est LinearSVC pondéré sur Bot-IoT binaire (§ 6).

**Effectifs (entraînement / test)**

| Jeu | Lignes | Classe la plus rare (entraînement) |
|---|---|---|
| NSL-KDD | 125 973 / 22 544 | U2R : 52 |
| UNSW-NB15 | 175 341 / 82 332 | Worms : 130 |
| Bot-IoT | 2 934 817 / 733 705 | Theft : 63 ; Normal : 382 |

## 3. Résultats, jeu par jeu

**Comment lire les colonnes :**
- le **rappel d'une classe** est la part de ses exemples que le modèle retrouve ;
- le **taux de fausses alertes** est la part du trafic normal prise pour une attaque ;
- le **F1 macro** est la moyenne du F1 des classes, chaque classe comptant autant, rare ou non.

### 3.1 NSL-KDD

| Multiclasse | F1 macro | Fausses alertes | Rappel R2L | Rappel U2R |
|---|---|---|---|---|
| LinearSVC standard | 55,4 | 7,2 | 3,0 | 23,9 |
| LinearSVC pondération | 53,2 | 7,7 | 11,1 | 38,8 |
| LinearSVC SMOTE | **59,7** | 9,3 | 33,5 | 50,7 |
| Naïve Bayes standard | 33,0 | 39,3 | 32,4 | 65,7 |
| Naïve Bayes pondération | 33,0 | 39,3 | 32,4 | 65,7 |
| Naïve Bayes SMOTE | 54,6 | **6,3** | 38,0 | 64,2 |

- **Sans correction, LinearSVC ignore R2L** : il range 2 793 des 2 887 R2L du test dans « normal ».
- **La pondération remonte U2R** de 23,9 à 38,8, mais le F1 macro baisse. Elle prédit davantage les classes rares, y compris à tort, donc leur précision chute.
- **SMOTE est la meilleure variante ici.** Elle crée en revanche une confusion nouvelle : 395 R2L classés U2R.
- **Le naïve Bayes standard envoie 3 424 flux normaux vers R2L.** Sa loi normale de R2L, estimée sur seulement 995 points, est trop large. SMOTE la réestime sur beaucoup plus de points : il n'en reste que 167, et les fausses alertes tombent de 39,3 % à 6,3 %.
- **Le binaire ne change pas avec les variantes** (F1 macro 75,2 environ pour LinearSVC), parce que le binaire de NSL-KDD est presque équilibré (67 343 normaux pour 58 630 attaques).

### 3.2 UNSW-NB15

| Multiclasse, LinearSVC | F1 macro | Fausses alertes | Analysis | Backdoor | DoS | Shellcode | Worms |
|---|---|---|---|---|---|---|---|
| standard | 33,6 | 38,2 | 0,0 | 0,0 | 7,3 | 0,0 | 0,0 |
| pondération | **40,0** | 42,0 | 59,4 | 4,8 | 47,0 | 59,8 | 81,8 |
| SMOTE | 35,6 | 42,4 | 60,0 | 18,9 | 18,9 | 84,7 | 81,8 |

- **Sans correction, quatre classes ne sont jamais prédites.** Le rappel vaut 0 pour Analysis, Backdoor, Shellcode et Worms.
- **Les deux corrections les font apparaître**, mais Exploits perd beaucoup : son rappel passe de 79,2 à 48,6 avec la pondération. C'est un échange, pas un gain net.
- **Les fausses alertes sont élevées dans toutes les variantes** (38 à 42 %). La première source est la confusion entre le trafic normal et Fuzzers : 10 256 normaux du test sont classés Fuzzers par LinearSVC standard. Le déséquilibre ne l'explique pas : ces deux classes se ressemblent dans l'espace des caractéristiques, et un séparateur linéaire ne les distingue pas.
- **En binaire, la pondération baisse nettement les fausses alertes** (40,0 → 29,7 %), contre un peu de détection perdue (98,5 → 93,3 %).
- **Le naïve Bayes est très faible sur ce jeu** : F1 macro de 9,4 à 11,7 en multiclasse, et en binaire il ne détecte que 19,4 % des attaques.

### 3.3 Bot-IoT

| Multiclasse, LinearSVC | F1 macro | Fausses alertes | Rappel Normal | Rappel Theft | Rappel Reconnaissance |
|---|---|---|---|---|---|
| standard | 49,8 | 97,9 | 2,1 | 0,0 | 56,9 |
| pondération | 50,2 | 93,7 | 6,3 | 0,0 | 94,3 |
| SMOTE | 48,0 | **3,2** | 96,8 | 93,8 | 99,0 |

- **Sur ce jeu, la classe rare est le trafic normal**, pas une attaque : 95 flux normaux dans le test, contre 733 610 attaques.
- **Sans correction, LinearSVC ne reconnaît presque aucun flux normal** : 2 sur 95 en multiclasse.
- **SMOTE corrige ce défaut**, avec un coût : 2 732 DoS du test sont alors classés « normal ». Ce sont des attaques manquées.
- **Le binaire montre le même échange.** LinearSVC pondéré retrouve les 95 normaux, mais classe 2 514 attaques comme normales. LinearSVC standard n'en laisse passer que 17, et rate 30 normaux.
- **Le F1 macro reste autour de 50 dans les trois variantes**, mais il ne mesure pas la même chose. En standard, il est bas parce que les normaux sont ratés. Avec SMOTE, il est bas parce que la précision de Normal et de Theft s'effondre : beaucoup de prédictions « normal » sont en fait des attaques.

## 4. Trois idées qui ressortent

### 4.1 Corriger le déséquilibre, c'est déplacer les erreurs

Aucune variante ne supprime les erreurs. Elles déplacent la frontière au profit des classes rares, et les grandes classes en paient le prix. Le bon choix dépend donc de ce que coûte chaque erreur :
- en détection d'intrusion, une attaque manquée coûte en général plus qu'une fausse alerte ;
- mais trop de fausses alertes noient l'analyste.

C'est pourquoi le rappel par classe et le taux de fausses alertes doivent être publiés ensemble, et non une seule mesure globale.

### 4.2 Une mesure globale peut cacher l'essentiel

- **Exactitude** : sur Bot-IoT, elle vaut 99,7 à 100 % pour tous les modèles en binaire, alors qu'ils diffèrent beaucoup sur les normaux.
- **F1 macro** : sur NSL-KDD, la pondération le fait baisser (55,4 → 53,2) alors qu'elle double presque le rappel d'U2R.

Une mesure globale résume ; seule la lecture classe par classe explique.

### 4.3 La pondération ne fait presque rien au naïve Bayes : pourquoi

Le naïve Bayes décide en additionnant deux termes :
- **le log a priori**, qui dit quelle part de chaque classe le modèle suppose avant de regarder le flux ;
- **la log-vraisemblance**, qui dit à quel point le flux ressemble à chaque classe.

Avec des poids identiques à l'intérieur de chaque classe, la pondération ne change que le premier terme : les a priori deviennent tous égaux. Mesure sur UNSW-NB15 (`outils/verifier_priors_nb.py`) :
- l'écart des log a priori atteint au plus **6,1** ;
- l'écart médian de vraisemblance entre les deux classes les plus probables vaut **246,4** ;
- seules **0,31 %** des prédictions changent.

Sur Bot-IoT, avec 11 caractéristiques seulement et un déséquilibre extrême (382 normaux contre 2,9 millions d'attaques), l'a priori pèse davantage. La pondération y fait bien bouger le binaire : fausses alertes de 32,6 à 9,5 %.

SMOTE, au contraire, change la forme des lois normales elles-mêmes, ce qui explique ses grands effets (§ 3.1).

## 5. Ce que ça apporte à notre lecture de l'article

Rappel des deux critiques de notre synthèse intermédiaire à Mulyanto et al. (2021) :

1. **Il manque une référence pondérée.** La Focal Loss contient deux ingrédients :
   - un poids α par classe ;
   - une modulation γ, qui réduit le poids des exemples déjà bien classés.

   Dans l'article, α vaut 0,25 (en binaire : 0,25 pour les attaques, 0,75 pour le trafic normal). Ce α ne rééquilibre donc pas les classes selon leur taille : la Focal Loss de l'article teste surtout γ. Or nos tests montrent, sur des modèles classiques, que **rééquilibrer les classes déplace déjà beaucoup les rappels** (UNSW-NB15 : quatre classes passent de 0 % à des rappels de 5 à 82 %). Sans CE pondérée en comparaison, on ne sait donc pas si γ fait mieux qu'une simple pondération des classes. C'est ce que teste l'expérience sur réseau (`notebooks/reseau.py`, plan 2 × 2 : γ = 0 ou 2, poids de l'article ou rééquilibrés) ; ces tests classiques ne la remplacent pas.
2. **Il manque le rappel par classe.** Nos tableaux le donnent pour chaque variante, et montrent qu'il raconte une histoire différente des moyennes (§ 4.2).

Ces chiffres servent aussi de **ligne de base**, c'est-à-dire de score qu'un réseau de neurones doit battre pour justifier sa complexité.

## 6. Limites et points d'attention

- **Une exécution n'a pas convergé** : LinearSVC pondéré sur Bot-IoT binaire, à 5 000 itérations. Ses chiffres sont à prendre avec prudence. On peut le relancer avec plus d'itérations si le groupe garde ce résultat.
- **Bot-IoT diffère de la version de l'article** : 3,67 millions de lignes chez nous, 3,12 millions annoncés dans l'article. Les chiffres ne sont donc pas directement comparables à ceux de l'article.
- **Sur NSL-KDD, le test contient des attaques absentes de l'entraînement** : une partie de l'erreur vient de la nouveauté, pas du déséquilibre.
- **SMOTE interpole aussi les colonnes one-hot** (les colonnes 0 ou 1 qui codent une catégorie). Il produit des valeurs intermédiaires qui ne correspondent à aucun protocole réel.
- **Les modèles ne sont pas réglés** : ces scores sont des lignes de base, pas les meilleurs possibles.
- **Une seule exécution pour standard et pondération**, qui sont déterministes. La dispersion de SMOTE entre graines est faible : 0,78 point au plus, toutes mesures confondues.

## 7. Suites possibles (à décider en groupe)

1. Harmoniser le protocole avec les autres parts du plan du 3/11 (mêmes découpages, mêmes mesures), pour un tableau commun.
2. Faire, sur un même petit réseau de neurones, la comparaison CE / CE pondérée / Focal Loss. Elle répond directement à la critique 1, et rejoint ce que le tuteur valorise (fonction de coût, optimiseur, simulation).
3. Relancer le seul cas non convergé si on garde le binaire de Bot-IoT.

## Fichiers

| Quoi | Où |
|---|---|
| Tableaux complets | `resultats/TABLEAUX.md`, `resultats/commun_*.csv` |
| Résultats bruts par jeu | `resultats/<jeu>/` : `resultats.csv`, `par_classe.csv`, `matrices.json` (matrices de confusion), `kaggle.log` |
| Notebook source | `notebooks/tests_classiques.py` |
| Vérification naïve Bayes | `outils/verifier_priors_nb.py` |
