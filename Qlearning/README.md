# Q-New Showcase (PyTorch, TensorFlow/Keras & Enum)

This archive contains a self-contained showcase for computing Q-learning `q_new` updates using Python's `IntEnum`, PyTorch, and TensorFlow/Keras.

## Contents
- `q_new_showcase.py` — Runnable script computing single-step and sequential `q_new` updates for both PyTorch and TensorFlow/Keras.
- `showcase_output.txt` — Captured console output and final Q-tables.
- `requirements.txt` — Python dependencies.

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python q_new_showcase.py
```
