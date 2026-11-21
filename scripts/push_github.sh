#!/usr/bin/env bash
# Push this project to GitHub with a Classic token.
#   bash scripts/push_github.sh ghp_xxx yourname/intelligent-lstm
set -euo pipefail
TOKEN="${1:?usage: push_github.sh <token> <owner/repo>}"
REPO="${2:?usage: push_github.sh <token> <owner/repo>}"
cd "$(dirname "$0")/.."
git add -A
git -c user.email=atelier@local -c user.name=Atelier commit -m "update" >/dev/null 2>&1 || true
if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "https://${TOKEN}@github.com/${REPO}.git"
else
  git remote add origin "https://${TOKEN}@github.com/${REPO}.git"
fi
git push -u origin main
echo "pushed -> https://github.com/${REPO}"
