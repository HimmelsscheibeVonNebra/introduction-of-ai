# From notebook to service: package, version, validate, serve
# A model that only exists inside a notebook cannot be used by anyone else.
# This script trains a pipeline, saves it TOGETHER with the metadata needed
# to trust it later (data fingerprint, library versions, metrics, expected
# inputs), then loads it the way a web service would and validates every
# request before predicting.

# %%
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
FEATURES = ["mean radius", "mean texture", "mean smoothness", "worst concave points", "worst area"]
cols = [list(data.feature_names).index(f) for f in FEATURES]
X, y = data.data[:, cols], data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

# %%
# Save the model and a "model card" with everything needed to reproduce and check it.
out = Path("model_registry") / "cancer-rf" / "v1"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")
meta = {
    "name": "cancer-rf",
    "version": "v1",
    "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "data_sha256": hashlib.sha256(X_train.tobytes()).hexdigest()[:16],
    "n_train": len(X_train),
    "features": FEATURES,
    "feature_ranges": {f: [float(X_train[:, j].min()), float(X_train[:, j].max())] for j, f in enumerate(FEATURES)},
    "metrics": {"test_accuracy": round(accuracy, 4)},
    "versions": {"python": platform.python_version().rsplit(".", 1)[0], "scikit-learn": sklearn.__version__.rsplit(".", 1)[0]},
    "classes": {"0": "malignant", "1": "benign"},
}
(out / "meta.json").write_text(json.dumps(meta, indent=2))
print("saved", sorted(p.name for p in out.iterdir()))
print(json.dumps({k: meta[k] for k in ["name", "version", "data_sha256", "metrics"]}, indent=2))

# %%
# --- what the serving process does: load once, then answer requests ---
class ModelService:
    def __init__(self, folder):
        self.model = joblib.load(folder / "model.joblib")
        self.meta = json.loads((folder / "meta.json").read_text())

    def predict(self, request: dict) -> dict:
        missing = [f for f in self.meta["features"] if f not in request]
        if missing:
            return {"error": f"missing features: {missing}"}
        x = np.array([[float(request[f]) for f in self.meta["features"]]])
        warnings = [f for j, f in enumerate(self.meta["features"])
                    if not self.meta["feature_ranges"][f][0] <= x[0, j] <= self.meta["feature_ranges"][f][1]]
        p = self.model.predict_proba(x)[0]
        label = self.meta["classes"][str(int(p.argmax()))]
        result = {"prediction": label, "confidence": round(float(p.max()), 3),
                  "model": f"{self.meta['name']}:{self.meta['version']}"}
        if warnings:
            result["warning"] = f"outside the training range: {warnings}"
        return result


service = ModelService(out)
typical = dict(zip(FEATURES, X_test[0]))
print("\nrequest 1:", service.predict(typical))
print("request 2:", service.predict({"mean radius": 14.1}))
odd = dict(typical, **{"worst area": 9000.0})
print("request 3:", service.predict(odd))

# %%
# In production the same class would sit behind an HTTP endpoint (FastAPI,
# Flask -- Python Lab Chapter 14) or a batch job. The registry folder makes
# "which model made this prediction?" answerable months later, and the
# saved feature ranges are the first line of defence against drift
# (next example).
