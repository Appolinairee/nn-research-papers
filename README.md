# Neural Network Research Papers

Repository for implementing and reproducing results from neural network research papers.

## Current Papers

### 1. Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems (2021)

**Paper:** Mulyanto et al., Symmetry 2021  
**Focus:** Focal Loss for imbalanced datasets (NSL-KDD, UNSW-NB15, Bot-IoT)

#### Models Implemented
- **DNN (Deep Neural Network)** - Multi-layer perceptron with focal loss
- **CNN (Convolutional Neural Network)** - Coming soon
- **Shallow ML (SVM, Decision Tree, Naive Bayes)** - Coming soon

## Structure

```
nn-research-papers/
├── src/
│   ├── core/              # Backend (NumPy/CuPy)
│   ├── layers/            # Dense, etc.
│   ├── activations/       # ReLU, Sigmoid, Softmax
│   ├── losses/            # Focal Loss, Cross-Entropy
│   ├── data/              # Dataset loaders
│   ├── evaluation/        # Metrics
│   └── models/
│       ├── dnn/           # Deep Neural Networks
│       ├── cnn/           # Convolutional Networks
│       └── shallow/       # Shallow ML models
├── experiments/           # Training scripts
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
└── results/               # Experimental results
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Notebooks (Recommended)

See `notebooks/` for interactive experiments:
- `setup_colab.ipynb` - Colab environment setup
- `nsl_kdd_focal_loss_mlp.ipynb` - NSL-KDD experiments with DNN

### Scripts

```bash
python experiments/dnn_nsl_kdd.py
```

## Tests

```bash
pytest tests/
```

## Paper

See `Effectiveness of Focal Loss for Minority Classification.pdf`

## License

MIT

## Contributors

- Mulyanto Mulyanto
- Muhamad Faisal
- Setya Widyawan Prakosa
- Appolinaire (Implementation)
