#!/usr/bin/env bash
# Commit run data written by the engine. Retries with a rebase if Studio saved something at the same time.
set -e
git config user.name "cellshock-bot"
git config user.email "cellshock-bot@users.noreply.github.com"
git add runs providers.json profiles 2>/dev/null || true
# autoloop data (json only: data/autoloop/media/ is gitignored; the flock file is noise)
git add data/autoloop ':!data/autoloop/*.lock' 2>/dev/null || true
git diff --cached --quiet && { echo "nothing to save"; exit 0; }
git commit -q -m "engine: $1"
for i in 1 2 3 4 5; do
  git pull -q --rebase --autostash -X theirs origin "${GITHUB_REF_NAME:-main}" && git push -q && exit 0
  sleep $((i * 3))
done
echo "could not push run data" >&2; exit 1
