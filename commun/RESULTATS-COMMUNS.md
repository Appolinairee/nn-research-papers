# Résultats communs du groupe 40

> Généré le 01/01/2027. Une ligne = moyenne ± écart type sur 3 graines, sauf mention. **Conforme** = réglages du protocole commun proposé (lot 64, lr 1e-4, patience 25). Les lignes « Daniel » utilisent encore lot 1 024, lr 1e-3, patience 10 : elles seront relancées avec le protocole commun.

Mesures : F1 macro, rappel macro (= 1 − erreur équilibrée), taux de fausses alertes, rappel de chaque classe.

## NSL-KDD, binaire (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel attaque | Rappel normal |
|---|---|---|---|---|---|
| CE | 78.9 ± 0.8 | 81.0 ± 0.8 | 3.9 ± 1.0 | 66.0 | 96.1 |
| Focal Loss | 78.5 ± 1.0 | 80.6 ± 1.2 | 4.9 ± 2.2 | 66.1 | 95.1 |
| CE pondérée | 77.4 ± 1.9 | 79.7 ± 1.9 | 4.1 ± 2.4 | 63.6 | 95.9 |
| Ajust. logits (τ=1) | 79.0 ± 0.8 | 81.1 ± 0.9 | 4.0 ± 1.0 | 66.2 | 96.0 |

## NSL-KDD, multiclasse (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel DoS | Rappel Probe | Rappel R2L | Rappel U2R | Rappel normal |
|---|---|---|---|---|---|---|---|---|
| CE | 60.3 ± 1.2 | 57.1 ± 1.1 | 4.0 ± 0.4 | 84.7 | 68.9 | 8.7 | 27.4 | 96.0 |
| Focal Loss | 59.9 ± 2.4 | 56.7 ± 2.1 | 2.8 ± 0.1 | 83.0 | 68.7 | 9.0 | 25.4 | 97.2 |
| CE pondérée | 57.8 ± 2.5 | 63.3 ± 1.0 | 3.3 ± 0.4 | 81.3 | 71.2 | 15.4 | 51.7 | 96.7 |
| Ajust. logits (τ=1) | 56.2 ± 0.6 | 65.2 ± 1.4 | 5.8 ± 1.0 | 84.8 | 71.1 | 13.5 | 62.2 | 94.2 |

## UNSW-NB15, binaire (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel attaque | Rappel normal |
|---|---|---|---|---|---|
| CE | 85.8 ± 0.3 | 85.1 ± 0.3 | 27.1 ± 0.8 | 97.4 | 72.9 |
| Focal Loss | 89.5 ± 1.0 | 89.2 ± 1.1 | 15.8 ± 2.6 | 94.2 | 84.2 |
| CE pondérée | 87.4 ± 0.7 | 86.9 ± 0.8 | 22.1 ± 1.8 | 95.9 | 77.9 |
| Ajust. logits (τ=1) | 88.9 ± 0.7 | 88.5 ± 0.8 | 17.8 ± 2.5 | 94.9 | 82.2 |

## UNSW-NB15, multiclasse (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel Analysis | Rappel Backdoor | Rappel DoS | Rappel Exploits | Rappel Fuzzers | Rappel Generic | Rappel Normal | Rappel Reconnaissance | Rappel Shellcode | Rappel Worms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CE | 45.8 ± 0.8 | 48.1 ± 0.5 | 23.3 ± 2.2 | 0.8 | 6.4 | 12.0 | 87.9 | 46.6 | 96.6 | 76.7 | 80.2 | 59.7 | 14.4 |
| Focal Loss | 45.5 ± 1.6 | 48.8 ± 2.4 | 26.1 ± 6.5 | 0.9 | 10.9 | 11.4 | 84.3 | 50.9 | 96.5 | 73.9 | 80.7 | 58.9 | 19.7 |
| CE pondérée | 42.3 ± 0.6 | 61.6 ± 0.4 | 41.2 ± 0.5 | 20.0 | 43.9 | 36.9 | 49.6 | 62.9 | 96.2 | 58.8 | 83.8 | 83.3 | 81.1 |
| Ajust. logits (τ=1) | 41.2 ± 1.0 | 62.0 ± 0.6 | 40.4 ± 1.0 | 26.5 | 59.5 | 16.2 | 50.1 | 57.1 | 96.2 | 59.6 | 83.8 | 87.1 | 84.1 |

## Bot-IoT, binaire (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel attaque | Rappel normal |
|---|---|---|---|---|---|
| CE | 93.9 ± 0.5 | 96.1 ± 1.1 | 7.7 ± 2.2 | 100.0 | 92.3 |
| Focal Loss | 93.4 ± 1.3 | 96.0 ± 1.1 | 8.1 ± 2.2 | 100.0 | 91.9 |
| CE pondérée | 75.9 ± 2.1 | 99.5 ± 0.5 | 1.1 ± 1.1 | 100.0 | 98.9 |
| Ajust. logits (τ=1) | 54.8 ± 3.1 | 99.8 ± 0.1 | 0.0 ± 0.0 | 99.7 | 100.0 |

## Bot-IoT, multiclasse (DNN 3 couches, Daniel, non conforme)

| Perte | F1 macro | Rappel macro | Fausses alertes | Rappel DDoS | Rappel DoS | Rappel Normal | Rappel Reconnaissance | Rappel Theft |
|---|---|---|---|---|---|---|---|---|
| CE | 92.8 ± 1.3 | 90.7 ± 1.7 | 10.5 ± 7.4 | 97.0 | 98.0 | 89.5 | 96.1 | 72.9 |
| Focal Loss | 91.9 ± 1.2 | 90.0 ± 1.8 | 10.5 ± 7.4 | 96.6 | 98.7 | 89.5 | 96.8 | 68.8 |
| CE pondérée | 77.0 ± 1.9 | 96.7 ± 0.1 | 1.4 ± 0.6 | 94.3 | 98.1 | 98.6 | 98.8 | 93.8 |
| Ajust. logits (τ=1) | 69.3 ± 4.0 | 96.4 ± 0.8 | 4.2 ± 2.8 | 96.1 | 98.0 | 95.8 | 98.2 | 93.8 |

## Appolinaire, binaire (DNN 512-256-128, conforme, 3 graines sauf mention)

| Jeu | BCE | Focal Loss | CE pondérée | ASL | GBDT |
|---|---|---|---|---|---|
| NSL-KDD | 75.9 ± 1.1 | 74.0 ± 0.6 | 76.2 ± 1.2 | 80.6 | 78.7 (1 graine) |
| UNSW-NB15 | 81.8 | 87.6 | | 78.9 (1 graine) | |
| Bot-IoT | 92.6 | 98.3 | | 50.0 (effondrement) | |

Balayage de α (NSL-KDD binaire, γ = 2, graine 42) : 0,1 → 72,9 ; 0,25 → 74,7 ; 0,5 → 76,7 ; **0,75 → 79,1** ; 1 → 36,3. Rappel par classe : **à ajouter** (non exporté).

## Mame Lesse, arbres (1 graine)

| Jeu | Modèle | F1 macro | Exactitude équilibrée | Rappel Normal | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|---|---|
| NSL-KDD | Arbre de décision | 54.1 | 52.7 | 96.6 | 82.8 | 59.6 | 5.2 | 19.4 |
| NSL-KDD | Gradient Boosting | 60.6 | 58.5 | | | | | |
| UNSW-NB15 | Arbre de décision | 49.0 | 52.3 | | | | | |

Attaques jamais vues (NSL-KDD) : 33,5 % détectées comme attaques, contre 79,7 % pour les types connus.

## À faire avec le protocole commun

1. Relancer CE, CE pondérée, Focal Loss et perte ajustée (éq. 10 de Menon) sur les 3 jeux, 3 graines, en **sauvegardant les logits** de validation et de test.
2. Balayer τ ∈ {0 ; 0,5 ; 1 ; 1,5 ; 2 ; 3} sur la validation, appliquer le meilleur une seule fois au test.
3. Mesurer la calibration (ECE) avant et après température.
4. Exporter le rappel par classe pour tous les travaux.
