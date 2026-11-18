#!/usr/bin/env python3
"""Script to migrate imports from old structure to new structure."""

import re
from pathlib import Path

# Mapping of old imports to new imports
IMPORT_MIGRATIONS = {
    # Activations
    r"from src\.activations import": "from src.nn.activations import",
    r"from src\.activations\.": "from src.nn.activations.",
    
    # Losses
    r"from src\.losses import": "from src.nn.losses import",
    r"from src\.losses\.": "from src.nn.losses.",
    
    # Layers
    r"from src\.layers import": "from src.nn.layers import",
    r"from src\.layers\.": "from src.nn.layers.",
    
    # Optimizers
    r"from src\.optim import": "from src.nn.optim import",
    r"from src\.optim\.": "from src.nn.optim.",
    
    # Models
    r"from src\.models import Sequential": "from src.nn.models import Sequential",
    r"from src\.models\.sequential import": "from src.nn.models.sequential import",
    
    # Training
    r"from src\.training\.": "from src.nn.training.",
    
    # Regularization
    r"from src\.regularization import": "from src.nn.regularization import",
    
    # Metrics (moved to evaluation)
    r"from src\.metrics import": "from src.evaluation import",
    r"from src\.metrics\.classification import": "from src.evaluation.metrics import",
    
    # Experiments
    r"from src\.experiments import": "from src.nn.experiments import",
}


def migrate_file(file_path: Path) -> bool:
    """Migrate imports in a single file.
    
    Returns:
        True if file was modified
    """
    try:
        content = file_path.read_text()
        original_content = content
        
        # Apply all migrations
        for old_pattern, new_import in IMPORT_MIGRATIONS.items():
            content = re.sub(old_pattern, new_import, content)
        
        # Write back if changed
        if content != original_content:
            file_path.write_text(content)
            print(f"✓ Migrated {file_path}")
            return True
        
        return False
        
    except Exception as e:
        print(f"✗ Error migrating {file_path}: {e}")
        return False


def main():
    """Migrate all Python files in the project."""
    project_root = Path(__file__).parent
    
    # Directories to migrate
    directories = [
        project_root / "tests",
        project_root / "notebooks",
        project_root / "experiments",
        project_root / "src",
    ]
    
    total_migrated = 0
    
    for directory in directories:
        if not directory.exists():
            continue
        
        print(f"\nMigrating {directory.name}/...")
        
        # Find all Python files
        for py_file in directory.rglob("*.py"):
            if py_file.name == "migrate_imports.py":
                continue
            
            if migrate_file(py_file):
                total_migrated += 1
    
    print(f"\n{'='*60}")
    print(f"Migration complete! {total_migrated} files modified.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
