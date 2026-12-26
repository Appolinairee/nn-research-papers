# TODO - Prochaines Étapes

## ✅ Complété

- [x] Réorganiser structure (nn/, cnn/, shallow/)
- [x] Créer `src/nn/optim/` (SGD, Adam, Schedulers)
- [x] Créer `src/nn/training/` (training loops, history)
- [x] Créer `src/nn/models/` (Sequential)
- [x] Créer `src/nn/regularization.py` (L2)
- [x] Créer `src/nn/experiments/` (NSL-KDD config)
- [x] Créer `src/models/dnn/` (create_dnn_nsl_kdd)
- [x] Migrer imports dans tests/
- [x] Créer placeholders pour CNN et Shallow
- [x] Documentation (README, MIGRATION, STRUCTURE)

## 🔲 Tests

- [ ] Vérifier que tous les tests passent (`pytest tests/`)
- [ ] Corriger les imports manquants si nécessaire
- [ ] Ajouter tests pour nouveaux modules (optim, training)

## 🔲 Notebooks

- [ ] Mettre à jour `notebooks/nsl_kdd_focal_loss_mlp.ipynb`
  - Remplacer `from src.activations` → `from src.nn.activations`
  - Remplacer `from src.layers` → `from src.nn.layers`
  - Remplacer `from src.losses` → `from src.nn.losses`
  - Ajouter nouveaux imports (`optim`, `training`, etc.)
- [ ] Vérifier `notebooks/setup_colab.ipynb`

## 🔲 CNN Implementation

### Layers
- [ ] `src/cnn/layers/conv1d.py` - 1D Convolution layer
- [ ] `src/cnn/layers/pooling.py` - MaxPool1D, AvgPool1D
- [ ] `src/cnn/layers/flatten.py` - Flatten layer
- [ ] `src/cnn/layers/batchnorm.py` - Batch Normalization 1D

### Architecture
- [ ] `src/models/cnn/` - Create CNN architecture for NSL-KDD
  - Conv1D → ReLU → MaxPool1D → Conv1D → ReLU → MaxPool1D → Flatten → Dense → Softmax

### Tests
- [ ] Tests unitaires pour Conv1D (forward, backward)
- [ ] Tests unitaires pour MaxPool1D
- [ ] Tests unitaires pour Flatten
- [ ] Test intégration CNN complet

## 🔲 Shallow ML Implementation

### Wrappers
- [ ] `src/shallow/svm.py` - SVM wrapper (sklearn)
- [ ] `src/shallow/decision_tree.py` - Decision Tree wrapper
- [ ] `src/shallow/random_forest.py` - Random Forest wrapper
- [ ] `src/shallow/naive_bayes.py` - Naive Bayes wrapper

### Architecture
- [ ] `src/models/shallow/` - Factory functions
  - `create_svm_nsl_kdd()`
  - `create_dt_nsl_kdd()`
  - `create_rf_nsl_kdd()`
  - `create_nb_nsl_kdd()`

### Tests
- [ ] Tests pour wrappers shallow
- [ ] Test compatibilité avec `src.evaluation`

## 🔲 Experiments

### Scripts
- [ ] `experiments/train_dnn_nsl_kdd.py` - Script DNN
- [ ] `experiments/train_cnn_nsl_kdd.py` - Script CNN
- [ ] `experiments/train_shallow_nsl_kdd.py` - Script Shallow
- [ ] `experiments/compare_all.py` - Comparaison complète

### Configs
- [ ] Config YAML pour chaque modèle
- [ ] Grid search hyperparamètres

## 🔲 Results & Analysis

- [ ] Créer scripts de visualisation
- [ ] Tableaux comparatifs (comme dans le paper)
- [ ] Matrices de confusion
- [ ] Courbes ROC
- [ ] Analyse par classe (Normal, DoS, Probe, R2L, U2R)

## 🔲 Documentation

- [ ] Docstrings complètes pour tous les modules
- [ ] Tutorial notebooks
  - Getting Started
  - DNN from scratch
  - CNN implementation
  - Comparing with Shallow ML
- [ ] API reference documentation
- [ ] Contribution guidelines

## 🔲 Optimization

- [ ] Profiling performance
- [ ] Vectorisation optimisations
- [ ] Support CuPy (GPU)
- [ ] Parallélisation data loading
- [ ] Cache compiled models

## 🔲 Features

- [ ] Checkpointing (save/load models)
- [ ] TensorBoard logging
- [ ] Cross-validation utilities
- [ ] Data augmentation strategies
- [ ] Ensemble methods

## 📊 Priority

### High Priority (Next Steps)
1. ✅ Tester que tous les tests passent
2. Mettre à jour notebooks
3. Implémenter Conv1D pour CNN
4. Créer wrappers sklearn pour Shallow

### Medium Priority
1. Scripts d'expériences complets
2. Visualisations et comparaisons
3. Documentation complète

### Low Priority
1. Optimisations performance
2. Features avancées (checkpointing, ensembles)
3. Support GPU complet




To add by me

Gradient boosting + évaluation : 
la baseline manquante du papier, plus les fonctions communes (métriques, SMOTE, tableaux).