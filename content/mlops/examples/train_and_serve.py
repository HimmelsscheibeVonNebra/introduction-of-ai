# From notebook to service: package, version, validate, serve
# A model that lives only inside a notebook cannot help anyone else. Here we train a model,
# save it TOGETHER with a "model card" (notes about how it was made), load it back the way
# a web service would, and check every incoming request before answering it.

# %%
# Standard-library tools (they come with Python) and the libraries we need.
# hashlib makes a short "fingerprint" of data, json writes dictionaries as text,
# Path handles folder and file names, joblib saves a trained model to a file.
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

# %%
# Load a small medical data set that comes bundled with scikit-learn (no download).
# Each row is one tumour described by 30 measurements; the label says malignant (0) or benign (1).
data = load_breast_cancer()

# Keep only five measurements so the requests we type later stay short.
FEATURES = ["mean radius", "mean texture", "mean smoothness", "worst concave points", "worst area"]
cols = [list(data.feature_names).index(f) for f in FEATURES]
X, y = data.data[:, cols], data.target
print("rows:", X.shape[0], " features used:", X.shape[1])
print("first row:", {f: round(float(v), 3) for f, v in zip(FEATURES, X[0])})

# %%
# Split the rows: three quarters to learn from, one quarter kept hidden to test on.
# random_state=0 fixes the shuffle so everyone gets the same split.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

# Train a random forest (100 decision trees that vote), then measure accuracy on the hidden rows.
model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print("training rows:", len(X_train), " test rows:", len(X_test))
print("test accuracy:", round(accuracy, 4))

# %%
# Save the model into a "registry": one folder per model name and version.
# The folder name is the first answer to "which model made this prediction?".
out = Path("model_registry") / "cancer-rf" / "v1"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")

# The model card is a dictionary (names paired with values) holding everything we will want to
# know months later: when, from which data, which inputs are allowed, how good it was.
# A data "fingerprint" (hash) changes if even one training number changes.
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
print("allowed range of 'worst area':", meta["feature_ranges"]["worst area"])

# %%
# What a serving process does: load the model ONCE, then answer many requests.
# A class bundles data (the model and its card) with the functions that use them.
# __init__ runs once when the service is created; predict runs for every request.
class ModelService:
    def __init__(self, folder):
        self.model = joblib.load(folder / "model.joblib")
        self.meta = json.loads((folder / "meta.json").read_text())

    def predict(self, request: dict) -> dict:
        # Check 1: every feature the model needs must be in the request.
        missing = [f for f in self.meta["features"] if f not in request]
        if missing:
            return {"error": f"missing features: {missing}"}
        # Put the values in the same order as in training: one row, five columns.
        x = np.array([[float(request[f]) for f in self.meta["features"]]])
        # Check 2: a value outside the range seen in training is suspicious. Warn, do not guess silently.
        warnings = [f for j, f in enumerate(self.meta["features"])
                    if not self.meta["feature_ranges"][f][0] <= x[0, j] <= self.meta["feature_ranges"][f][1]]
        # Predict: probabilities for the two classes; take the bigger one.
        p = self.model.predict_proba(x)[0]
        label = self.meta["classes"][str(int(p.argmax()))]
        # Always report WHICH model version answered.
        result = {"prediction": label, "confidence": round(float(p.max()), 3),
                  "model": f"{self.meta['name']}:{self.meta['version']}"}
        if warnings:
            result["warning"] = f"outside the training range: {warnings}"
        return result


# %%
# Start the service and send it three requests: a normal one, an incomplete one,
# and one with an absurd "worst area" value.
service = ModelService(out)
typical = dict(zip(FEATURES, X_test[0]))
print("request 1:", service.predict(typical))
print("request 2:", service.predict({"mean radius": 14.1}))
odd = dict(typical, **{"worst area": 9000.0})
print("request 3:", service.predict(odd))

# %%
# In production the same class would sit behind an HTTP endpoint (FastAPI, Flask) or a batch job.
# The registry folder makes "which model made this prediction?" answerable months later, and the
# saved feature ranges are the first line of defence against drift (next example).
# Try: add a "v2" folder trained on all 30 features, and make the service choose the version by name.
