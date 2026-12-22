# Méthode — ce qui a marché sur nos autres projets

## Fongbe tonal ASR (`zindi-fongbe-asr/research/`)

Structure : `articles/` ( PDFs + fiches de lecture), `gagnants/` (solutions
publiques des comps précédentes), `fiches/`, `methodes.md`, `plan_de_test.md`.

Ce qui a marché :
- **Chercher d'abord les gagnants des comps précédentes** sur le même dataset
  (ils sont publics, avec code+modèles) avant toute innovation
- Fiches de lecture par article → extraction des techniques testables
- `plan_de_test.md` : liste ordonnée d'expériences par coût/bénéfice
- Les solutions gagnantes dictent les features/architectures — on itère
  dessus, on ne repart pas de zéro

## Financial Stress (`challenges/Financial_Stress_Prediction_Challenge/docs/RESEARCH.md`)

Structure : un seul RESEARCH.md listant les repos publics des comps
précédentes sur le **même dataset** (AI4EAC, éditions juil/oct 2026).

Ce qui a marché :
- Le dataset était **réutilisé** entre comps → les solutions des éditions
  passées sont directement applicables (gagnant 1er prix cloné, FE 926
  features documentée, LightGBM+isotonic → +0.04 LB)
- Techniques kaggle génériques listées en fin de doc (pseudo-labeling,
  target encoding, features d'unicité)
- Chaque repo noté avec : score local, score LB, ce qui est réutilisable

## TelcoRetrieve (`challenges/TelcoRetrieve/docs/RESEARCH.md`)

Structure : RESEARCH.md + `docs/forum/` (threads Zindi) + `external/`
(repo officiel cloné + guidebook + slides).

Ce qui a marché :
- Vérifier d'abord si la comp est **inédite** (pas de comp passée comparable)
- Récupérer toutes les ressources officielles (repo, docs, forum)
- Cartographier les approches des participants (repos clonés)

## Application à nn-research-papers

Le problème est différent : pas une comp avec leaderboard, mais la
**reproduction/validation d'un papier**. La méthode adaptée :

1. ✅ Fait — audit complet du papier (baselines citées, protocole flou,
   code absent)
2. ✅ Fait — code source du labo trouvé (préprocessing réel)
3. ✅ En cours — run avec leur protocole (KDDTest-21 + MinMax)
4. **À faire** — chercher des papiers **reproductibles** sur le même
   problème (packages de réplication, seeds documentés) plutôt que des
   papiers invérifiables
5. **À faire** — la vraie valeur ajoutée : un benchmark **honnete** de
   WCE vs FL vs ASL vs logit-adjustment sur NSL-KDD avec protocole
   documenté — personne ne l'a fait proprement
