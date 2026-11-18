#!/bin/bash
# Verify project structure is complete

echo "========================================="
echo "Project Structure Verification"
echo "========================================="
echo ""

# Check key directories exist
echo "📁 Checking directory structure..."
dirs=(
    "src/core"
    "src/data"
    "src/evaluation"
    "src/nn/activations"
    "src/nn/layers"
    "src/nn/losses"
    "src/nn/optim"
    "src/nn/training"
    "src/nn/models"
    "src/nn/experiments"
    "src/cnn"
    "src/cnn/layers"
    "src/shallow"
    "src/models/dnn"
    "src/models/cnn"
    "src/models/shallow"
)

for dir in "${dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo "  ✓ $dir"
    else
        echo "  ✗ $dir (MISSING)"
    fi
done

echo ""
echo "📄 Checking key files..."
files=(
    "src/nn/optim/sgd.py"
    "src/nn/optim/adam.py"
    "src/nn/training/sequential.py"
    "src/nn/models/sequential.py"
    "src/nn/regularization.py"
    "src/models/dnn/__init__.py"
    "README.md"
    "MIGRATION.md"
    "STRUCTURE.md"
)

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (MISSING)"
    fi
done

echo ""
echo "========================================="
echo "✅ Structure verification complete!"
echo "========================================="
