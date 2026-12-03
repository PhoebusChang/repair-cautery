#!/bin/bash
set -e
python -m venv .venv
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "done. run the steps in order:"
echo "  python steps/01_direction.py"
echo "  python steps/02_repair.py"
echo "  python steps/03_attack.py"
echo "  python steps/04_figures.py"
