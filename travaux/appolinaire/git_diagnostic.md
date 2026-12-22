# Diagnostic Git - Problème de Commit

## Causes Possibles

### 1. ❌ User.name et user.email non configurés

Git ne peut pas faire de commit sans identité.

**Solution:**
```bash
git config --global user.name "Votre Nom"
git config --global user.email "votre.email@example.com"
```

Ou pour ce projet seulement:
```bash
git config user.name "Votre Nom"
git config user.email "votre.email@example.com"
```

---

### 2. ❌ Aucun fichier staged

Vous devez ajouter les fichiers avant de commiter.

**Solution:**
```bash
# Voir les changements
git status

# Ajouter tous les fichiers
git add .

# Ou ajouter sélectivement
git add src/nn/
git add src/cnn/
git add src/shallow/
git add README.md MIGRATION.md STRUCTURE.md

# Puis commiter
git commit -m "feat: reorganize project structure with nn/, cnn/, shallow/"
```

---

### 3. ❌ Message de commit manquant ou vide

**Solution:**
```bash
# Toujours utiliser -m avec un message
git commit -m "feat: reorganize project structure"

# Ou laisser git ouvrir l'éditeur
git commit
```

---

### 4. ❌ Hook pre-commit qui échoue

Si un hook `.git/hooks/pre-commit` existe et échoue, le commit est bloqué.

**Solution:**
```bash
# Voir si un hook existe
ls -la .git/hooks/

# Désactiver temporairement
git commit --no-verify -m "feat: reorganize structure"

# Ou corriger l'erreur du hook
```

---

### 5. ❌ Index corrompu

**Solution:**
```bash
# Reconstruire l'index
rm -f .git/index
git reset
git add .
git commit -m "feat: reorganize structure"
```

---

## 🔍 Commandes de Diagnostic

Exécutez ces commandes pour identifier le problème:

```bash
# 1. Vérifier identité
git config user.name
git config user.email

# 2. Voir l'état
git status

# 3. Voir les fichiers staged
git diff --cached --name-only

# 4. Voir les hooks
ls -la .git/hooks/

# 5. Tester un commit dry-run
git commit --dry-run -m "test"
```

---

## ✅ Commandes pour Commiter la Réorganisation

```bash
# 1. Configurer identité si nécessaire
git config user.name "Appolinaire"
git config user.email "appolinaire@example.com"

# 2. Ajouter tous les changements
git add .

# 3. Vérifier ce qui sera commité
git status

# 4. Commiter
git commit -m "feat: reorganize project structure

- Move layers, activations, losses to src/nn/
- Create src/nn/optim/ (SGD, Adam, Schedulers)
- Create src/nn/training/ (training loops, history)
- Create src/nn/models/ (Sequential container)
- Create src/nn/experiments/ (NSL-KDD configs)
- Create src/nn/regularization.py
- Create src/models/dnn/ with DNN architecture
- Create placeholders for src/cnn/ and src/shallow/
- Migrate all imports in tests/
- Add documentation (README, MIGRATION, STRUCTURE, TODO)"

# 5. Vérifier le commit
git log -1 --stat
```

---

## 🚨 Message d'Erreur Spécifique?

Si vous avez un message d'erreur précis, voici les solutions courantes:

### "Please tell me who you are"
```bash
git config user.name "Votre Nom"
git config user.email "email@example.com"
```

### "nothing to commit"
```bash
git add .
git status  # Vérifier qu'il y a des changements
```

### "Pre-commit hook failed"
```bash
# Voir l'erreur du hook
cat .git/hooks/pre-commit

# Corriger ou bypass
git commit --no-verify -m "message"
```

### "Unable to create index.lock"
```bash
# Supprimer le lock file
rm -f .git/index.lock
```

---

## 📝 Fichiers Créés/Modifiés dans cette Réorganisation

**Nouveaux dossiers:**
- `src/nn/optim/`
- `src/nn/training/`
- `src/nn/models/`
- `src/nn/experiments/`
- `src/cnn/`
- `src/cnn/layers/`
- `src/shallow/`

**Nouveaux fichiers:**
- `src/nn/optim/{sgd.py, adam.py, scheduler.py}`
- `src/nn/training/{sequential.py, single_neuron.py, history.py, diagnostics.py}`
- `src/nn/models/sequential.py`
- `src/nn/regularization.py`
- `src/nn/metrics.py`
- `src/nn/experiments/nsl_kdd.py`
- `src/models/dnn/__init__.py`
- `src/evaluation/metrics.py`
- `MIGRATION.md`
- `STRUCTURE.md`
- `TODO.md`
- `README.md` (modifié)

**Fichiers déplacés:**
- `src/activations/` → `src/nn/activations/`
- `src/layers/` → `src/nn/layers/`
- `src/losses/` → `src/nn/losses/`

**Fichiers migrés (imports):**
- Tous les fichiers dans `tests/`

---

## ⚠️ Assurez-vous de

1. ✅ Ne pas commiter de fichiers sensibles (`.env`, tokens, etc.)
2. ✅ Ne pas commiter `__pycache__/` (déjà dans `.gitignore`)
3. ✅ Vérifier `.gitignore` avant le commit

Vérification:
```bash
git status --ignored
```
