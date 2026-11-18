# Structure Complète du Projet

## Vue d'ensemble

```
nn-research-papers/
├── src/
│   ├── core/              # 🔧 Backend NumPy/CuPy (PARTAGÉ)
│   ├── data/              # 📊 Chargement datasets (PARTAGÉ)
│   ├── evaluation/        # 📈 Métriques, rapports (PARTAGÉ)
│   │
│   ├── nn/                # 🧠 Neural Networks (DNN)
│   ├── cnn/               # 🔲 Convolutional NN (TODO)
│   ├── shallow/           # 🌳 Shallow ML sklearn (TODO)
│   │
│   └── models/            # 🏗️ Architectures spécifiques
│       ├── dnn/           # Architecture DNN
│       ├── cnn/           # Architecture CNN (TODO)
│       └── shallow/       # Wrappers shallow (TODO)
│
├── experiments/           # 🧪 Scripts d'entraînement
├── notebooks/             # 📓 Jupyter notebooks
├── tests/                 # ✅ Tests unitaires
└── results/               # 📊 Résultats expérimentaux
    ├── dnn/
    ├── cnn/
    └── shallow/
```

## Détails par Module

### 🔧 `src/core/` - PARTAGÉ PAR TOUS
Backend pour NumPy/CuPy, types communs.

**Utilisateurs:** NN, CNN, Shallow ML

```python
from src.core.backend import get_backend, NumpyBackend
from src.core.types import Array
```

---

### 📊 `src/data/` - PARTAGÉ PAR TOUS
Chargement et prétraitement des datasets.

**Utilisateurs:** NN, CNN, Shallow ML

```python
from src.data.nsl_kdd import load_nsl_kdd, NSLKDD_CLASSES
from src.data.augmentation import augment_images
```

**Contenu:**
- `nsl_kdd.py` - NSL-KDD dataset loader
- `augmentation.py` - Data augmentation utilities

---

### 📈 `src/evaluation/` - PARTAGÉ PAR TOUS
Métriques et rapports d'évaluation.

**Utilisateurs:** NN, CNN, Shallow ML

```python
from src.evaluation import (
    classification_report,
    ClassificationReport,
    multiclass_accuracy,
    evaluate_multiclass,
)
```

**Contenu:**
- `classification.py` - Classification reports
- `metrics.py` - Accuracy, precision, recall, F1

---

### 🧠 `src/nn/` - DEEP NEURAL NETWORKS (DNN)

Composants pour réseaux de neurones denses (MLP/DNN).

**Structure:**
```
nn/
├── activations/       # ReLU, Sigmoid, Softmax, Dropout
├── layers/            # Dense, SingleNeuron
├── losses/            # CrossEntropy, FocalLoss
├── optim/             # SGD, Adam, Schedulers
├── training/          # Training loops, history
├── models/            # Sequential container
├── experiments/       # Experiment configs
├── regularization.py  # L2, etc.
└── metrics.py         # NN-specific metrics
```

**Exemple:**
```python
from src.nn.layers import Dense
from src.nn.activations import ReLU, Softmax
from src.nn.losses import MulticlassFocalLoss
from src.nn.optim import Adam
from src.nn.models import Sequential
from src.nn.training import train_multiclass_classifier

model = Sequential([
    Dense(input_dim=125, output_dim=512),
    ReLU(),
    Dense(input_dim=512, output_dim=5),
    Softmax(),
])

history = train_multiclass_classifier(
    model=model,
    loss_fn=MulticlassFocalLoss(gamma=2.0),
    optimizer=Adam(lr=0.001),
    X_train=X_train,
    y_train=y_train,
    epochs=100,
)
```

---

### 🔲 `src/cnn/` - CONVOLUTIONAL NEURAL NETWORKS (TODO)

Composants pour réseaux convolutifs (1D pour données séquentielles).

**Structure prévue:**
```
cnn/
├── layers/
│   ├── conv1d.py      # 1D Convolution
│   ├── pooling.py     # MaxPool1D, AvgPool1D
│   ├── flatten.py     # Flatten layer
│   └── batchnorm.py   # Batch normalization
└── ...
```

**Exemple futur:**
```python
from src.cnn.layers import Conv1D, MaxPool1D, Flatten
from src.nn.layers import Dense
from src.nn.models import Sequential

model = Sequential([
    Conv1D(in_channels=1, out_channels=64, kernel_size=3),
    ReLU(),
    MaxPool1D(pool_size=2),
    Flatten(),
    Dense(input_dim=..., output_dim=5),
    Softmax(),
])
```

**Note:** CNN partage avec `src.nn` :
- Activations (ReLU, Softmax, etc.)
- Losses (CrossEntropy, FocalLoss)
- Optimizers (SGD, Adam)
- Training infrastructure
- Models (Sequential)

---

### 🌳 `src/shallow/` - SHALLOW MACHINE LEARNING (TODO)

Wrappers pour modèles scikit-learn (SVM, Decision Tree, etc.).

**Structure prévue:**
```
shallow/
├── svm.py             # SVM wrapper
├── decision_tree.py   # Decision Tree wrapper
├── random_forest.py   # Random Forest wrapper
└── naive_bayes.py     # Naive Bayes wrapper
```

**Exemple futur:**
```python
from src.shallow import SVMClassifier
from src.data import load_nsl_kdd
from src.evaluation import classification_report

data = load_nsl_kdd(...)
model = SVMClassifier(kernel='rbf', C=1.0)
model.fit(data.X_train, data.y_train)
report = classification_report(model, data.X_test, data.y_test)
```

**⚠️ IMPORTANT:** 
`src.shallow` N'IMPORTE JAMAIS `src.nn` ou `src.cnn` !
Utilise seulement:
- `src.core`
- `src.data`
- `src.evaluation`
- `sklearn.*`

---

### 🏗️ `src/models/` - ARCHITECTURES SPÉCIFIQUES

Architectures pré-définies pour chaque famille de modèles.

#### `src/models/dnn/`
```python
from src.models.dnn import create_dnn_nsl_kdd

model = create_dnn_nsl_kdd(
    input_dim=125,
    num_classes=5,
    hidden_layers=[512, 256, 128],
    dropout_rate=0.2,
)
```

#### `src/models/cnn/` (TODO)
```python
from src.models.cnn import create_cnn_nsl_kdd

model = create_cnn_nsl_kdd(
    input_shape=(125, 1),
    num_classes=5,
    filters=[64, 128, 256],
)
```

#### `src/models/shallow/` (TODO)
```python
from src.models.shallow import create_svm_nsl_kdd

model = create_svm_nsl_kdd(kernel='rbf', C=1.0)
```

---

## Principes de Dépendances

### ✅ Autorisé

```
shallow → data, evaluation, core
nn     → data, evaluation, core
cnn    → nn, data, evaluation, core
```

### ❌ Interdit

```
shallow ❌→ nn
shallow ❌→ cnn
nn      ❌→ cnn
```

---

## Dossiers de Résultats

```
results/
├── dnn/
│   ├── nsl_kdd_crossentropy/
│   └── nsl_kdd_focalloss/
├── cnn/
│   └── nsl_kdd_conv1d/
└── shallow/
    ├── nsl_kdd_svm/
    ├── nsl_kdd_dt/
    └── nsl_kdd_rf/
```

---

## État d'Implémentation

### ✅ Implémenté
- [x] `src/core/`
- [x] `src/data/`
- [x] `src/evaluation/`
- [x] `src/nn/` (complet)
- [x] `src/models/dnn/`

### 🔲 À Implémenter
- [ ] `src/cnn/layers/` (Conv1D, MaxPool1D, Flatten)
- [ ] `src/models/cnn/`
- [ ] `src/shallow/` (wrappers sklearn)
- [ ] `src/models/shallow/`

---

## Import depuis la Racine

Pour simplifier, importer via `src`:

```python
from src import (
    # NN components
    Dense, ReLU, Softmax, Dropout,
    MulticlassCrossEntropy, MulticlassFocalLoss,
    SGD, Adam,
    Sequential,
    train_multiclass_classifier,
    
    # Data
    load_nsl_kdd,
    
    # Evaluation
    classification_report,
    multiclass_accuracy,
    
    # Models
    create_dnn_nsl_kdd,
)
```
