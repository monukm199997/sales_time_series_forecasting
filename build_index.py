# build_index.py
import os, joblib

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models", "items")
OUT = os.path.join(BASE_DIR, "master_models.pkl")

index = {}
for fname in os.listdir(MODELS_DIR):
    if not fname.endswith(".pkl"):
        continue
    path = os.path.join("models", "items", fname)   # relative path
    try:
        obj = joblib.load(os.path.join(MODELS_DIR, fname))
        # we expect obj to be a Prophet model, so original name must come from filename
        orig = os.path.splitext(fname)[0].replace("_", " ")
    except Exception:
        orig = os.path.splitext(fname)[0]
    index[orig] = {"path": path, "safe_name": os.path.splitext(fname)[0]}
joblib.dump(index, OUT)
print("Built master_models.pkl with", len(index), "entries.")
