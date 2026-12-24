#!/bin/bash
# Sets up Study Feed in this folder, or brings it up to date.
# Needs Python 3.12, Node.js 20.19 or later, Google Chrome for the browser test, and the internet.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# .venv is for the app. .venv-converter is for the converter, which step 2 of the plan installs there.
for folder in .venv .venv-converter; do
  [ -x "$folder/bin/python" ] || python3.12 -m venv "$folder"
done
.venv/bin/python -m pip install --quiet --disable-pip-version-check -c constraints.txt -e ".[dev]"

npm --prefix web ci
npm --prefix web run build

echo "Ready. Start the app with: '$PWD/.venv/bin/study-feed' start"
