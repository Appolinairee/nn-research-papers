# Migration Guide: New Project Structure

## What Changed

La structure du projet a été réorganisée pour mieux séparer les composants Neural Networks (DNN/CNN) et Shallow ML.

### Ancienne structure → Nouvelle structure

```
src/
├── activations/     →  src/nn/activations/
├── layers/          →  src/nn/layers/
├── losses/          →  src/nn/losses/
└── (manquant)       →  src/nn/optim/
                     →  src/nn/training/
                     →  src/nn/regularization.py
                     →  src/nn/metrics.py
                     →  src/nn/models/
                     →  src/nn/experiments/
```

### Nouveaux modules créés

**`src/nn/optim/`** - Optimizers
- `SGD` - Stochastic Gradient Descent with momentum
- `Adam` - Adaptive Moment Estimation
- `ReduceLROnPlateau` - Learning rate scheduler

**`src/nn/training/`** - Training infrastructure
- `train_multiclass_classifier()` - Main training loop
- `TrainingHistory` - History tracking
- Diagnostics and monitoring tools

**`src/nn/regularization.py`** - Regularization
- `L2Regularization` - Ridge regularization

**`src/nn/models/`** - Model architectures
- `Sequential` - Sequential model container

**`src/nn/experiments/`** - Experiment configs
- `NSLKDDModelConfig` - NSL-KDD experiment configuration
- `run_nsl_kdd_comparison()` - Run experiments

**`src/models/dnn/`** - DNN architectures
- `create_dnn_nsl_kdd()` - Paper's DNN architecture

**`src/evaluation/metrics.py`** - Metrics (was src/metrics)
- `multiclass_accuracy()`

## Migration des imports

### Avant
```python
from src.activations import ReLU, Softmax
from src.layers import Dense
from src.losses import MulticlassCrossEntropy
from src.optim import Adam  # ❌ N'existait pas
from src.models import Sequential  # ❌ N'existait pas
```

### Après
```python
from src.nn.activations import ReLU, Softmax
from src.nn.layers import Dense
from src.nn.losses import MulticlassCrossEntropy
from src.nn.optim import Adam
from src.nn.models import Sequential
```

### API simplifiée (recommandée)
```python
from src import (
    Dense, ReLU, Softmax,
    MulticlassCrossEntropy,
    Adam,
    Sequential,
    train_multiclass_classifier,
)
```

## Tests

Tous les imports dans `tests/` ont été migrés automatiquement.

Pour vérifier que tout fonctionne:
```bash
pytest tests/
```

## Notebooks

Les notebooks dans `notebooks/` doivent être mis à jour manuellement:

1. Remplacer `from src.activations` par `from src.nn.activations`
2. Remplacer `from src.layers` par `from src.nn.layers`
3. Remplacer `from src.losses` par `from src.nn.losses`
4. Ajouter les nouveaux imports (`optim`, `training`, etc.)

Ou utiliser l'API simplifiée via `from src import ...`

## Structure finale

```
src/
├── core/              # Backend (NumPy/CuPy) - partagé par tous
├── data/              # Chargement des données - partagé par tous
├── evaluation/        # Métriques, classification report - partagé par tous
├── nn/                # Composants Neural Networks (DNN + CNN)
│   ├── activations/   # ReLU, Sigmoid, Softmax, Dropout
│   ├── layers/        # Dense, SingleNeuron (+ Conv1D à venir)
│   ├── losses/        # Cross-entropy, Focal Loss
│   ├── optim/         # SGD, Adam, Schedulers
│   ├── training/      # Training loops, history, diagnostics
│   ├── models/        # Sequential container
│   ├── experiments/   # Experiment configs
│   ├── metrics.py     # NN-specific metrics
│   └── regularization.py  # L2, etc.
└── models/            # Architectures spécifiques
    ├── dnn/           # Deep Neural Networks
    ├── cnn/           # Convolutional Networks (TODO)
    └── shallow/       # Shallow ML (sklearn wrappers, TODO)
```

## Prochaines étapes

1. ✅ Structure réorganisée
2. ✅ Modules NN créés (optim, training, etc.)
3. ✅ Imports migrés dans tests
4. 🔲 Mettre à jour notebooks
5. 🔲 Implémenter architectures CNN
6. 🔲 Implémenter wrappers Shallow ML

