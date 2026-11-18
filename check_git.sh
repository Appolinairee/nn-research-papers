#!/bin/bash

echo "=== Git Status Check ==="
echo ""

# Check if in git repo
if git rev-parse --git-dir > /dev/null 2>&1; then
    echo "✓ In git repository"
else
    echo "✗ Not in git repository"
    exit 1
fi

echo ""
echo "=== Current Branch ==="
git branch --show-current

echo ""
echo "=== Git Status ==="
git status --short

echo ""
echo "=== Staged Files ==="
git diff --cached --name-only

echo ""
echo "=== Unstaged Files ==="
git diff --name-only

echo ""
echo "=== Untracked Files ==="
git ls-files --others --exclude-standard

echo ""
echo "=== Last Commit ==="
git log -1 --oneline

echo ""
echo "=== Git Config (user) ==="
git config user.name
git config user.email

echo ""
echo "=== Trying to add files ==="
git add -A
echo "Files added (if any)"

echo ""
echo "=== Status after add ==="
git status --short

echo ""
echo "=== If you want to commit, run: ==="
echo "git commit -m 'feat: reorganize project structure with nn/, cnn/, shallow/ modules'"
