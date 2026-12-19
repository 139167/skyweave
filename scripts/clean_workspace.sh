#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

find skyweave tests -type d -name "__pycache__" -prune -exec rm -rf {} +
find skyweave tests -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete
rm -rf .pytest_cache .ruff_cache
find . -path "./.venv" -prune -o -name ".DS_Store" -type f -print0 | xargs -0 rm -f

# `runs/` is ignored training scratch. Clean only empty directories and the
# known zero-byte render smoke files; never remove non-empty experiment logs.
rm -f runs/test_3d.mp4 runs/test_3d.png
find runs -type d -empty -delete 2>/dev/null || true

echo "Cleaned Python caches, OS metadata and empty run directories."
