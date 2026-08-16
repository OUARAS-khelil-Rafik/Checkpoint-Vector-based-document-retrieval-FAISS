#!/bin/bash
set -e

echo "Creating project virtual environment..."
python3 -m venv .venv

echo "Activating environment..."
source .venv/bin/activate

echo "Upgrading pip tooling..."
python -m pip install --upgrade pip setuptools wheel

echo "Installing project dependencies..."
pip install -r requirements.txt

echo "Registering Jupyter kernel..."
python -m ipykernel install --user --name vector-faiss --display-name "Python (Vector FAISS)"

echo ""
echo "Installation complete."
echo "Run: source .venv/bin/activate"
echo "Then: python src/verify_environment.py"
