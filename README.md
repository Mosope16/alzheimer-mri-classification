# Alzheimer's Disease MRI Classification & Explainability System

A modular, explainable deep learning framework for classifying brain MRI scans for Alzheimer's Disease detection. Designed specifically for CPU-compatible academic research with robust subject-level data splitting, multi-architecture evaluation, and Grad-CAM interpretability.

## Key Features
- **Multiple Architectures**: Custom lightweight CNN, ResNet50, and EfficientNet-B0 optimized for CPU training.
- **Leakage-Free Validation**: Strict subject-level data splitting to ensure slices from the same MRI volume/patient do not leak across training and validation sets.
- **Explainable AI (XAI)**: Integrated Grad-CAM visualizations to highlight key brain regions (such as the hippocampus) driving model predictions.
- **Production-Ready API & UI**: FastAPI backend serving predictions and Grad-CAM heatmaps alongside a responsive React frontend.

## Project Structure
- `data/`: Raw and processed dataset storage.
- `notebooks/`: Exploratory data analysis and pipeline validation notebooks.
- `src/`: Core codebase (`data/`, `models/`, `training/`, `evaluation/`, `explainability/`).
- `models/`: Saved model checkpoints.
- `results/`: Experiment figures, metrics, and Grad-CAM outputs.
- `app/`: FastAPI backend and React frontend.
- `configs/`: YAML experiment configuration files.
- `tests/`: Unit and integration test suite.

## Installation & Setup
1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
