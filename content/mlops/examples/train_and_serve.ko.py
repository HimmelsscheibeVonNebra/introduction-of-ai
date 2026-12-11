# 노트북에서 서비스로: 포장하고, 버전을 붙이고, 검증하고, 서빙하기
# 노트북 안에만 있는 모델은 다른 사람에게 도움이 되지 않습니다. 여기서는 모델을 학습하고,
# "모델 카드"(모델을 어떻게 만들었는지 적은 메모)와 함께 저장한 다음, 웹 서비스처럼 다시 불러와서
# 들어오는 요청을 하나하나 검사한 뒤에 답합니다.

# %%
# 표준 라이브러리(Python에 기본으로 들어 있는 도구)와 필요한 라이브러리를 불러옵니다.
# hashlib는 데이터의 짧은 "지문"을 만들고, json은 딕셔너리를 글자로 적고,
# Path는 폴더와 파일 이름을 다루고, joblib는 학습된 모델을 파일로 저장합니다.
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
# scikit-learn에 들어 있는 작은 의료 데이터를 불러옵니다(다운로드 없음).
# 한 행은 종양 하나이고 측정값이 30개입니다. 레이블은 악성(0) 또는 양성(1)입니다.
data = load_breast_cancer()

# 뒤에서 직접 입력할 요청이 짧아지도록 측정값 다섯 개만 씁니다.
FEATURES = ["mean radius", "mean texture", "mean smoothness", "worst concave points", "worst area"]
cols = [list(data.feature_names).index(f) for f in FEATURES]
X, y = data.data[:, cols], data.target
print("rows:", X.shape[0], " features used:", X.shape[1])
print("first row:", {f: round(float(v), 3) for f, v in zip(FEATURES, X[0])})

# %%
# 행을 나눕니다. 4분의 3은 학습에 쓰고, 4분의 1은 숨겨 두었다가 시험에 씁니다.
# random_state=0은 섞는 방식을 고정해서 누가 실행해도 같은 분할이 나오게 합니다.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

# 랜덤 포레스트(투표하는 결정 트리 100개)를 학습하고, 숨겨 둔 행으로 정확도를 잽니다.
model = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print("training rows:", len(X_train), " test rows:", len(X_test))
print("test accuracy:", round(accuracy, 4))

# %%
# 모델을 "레지스트리"에 저장합니다. 모델 이름과 버전마다 폴더 하나를 둡니다.
# 폴더 이름이 "이 예측은 어느 모델이 했나요?"에 대한 첫 번째 답입니다.
out = Path("model_registry") / "cancer-rf" / "v1"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")

# 모델 카드는 딕셔너리(이름과 값의 짝)입니다. 몇 달 뒤에 알고 싶어질 내용을 모두 담습니다.
# 언제, 어떤 데이터로 만들었는지, 어떤 입력이 허용되는지, 성능이 어땠는지.
# 데이터의 "지문"(해시)은 학습 숫자가 하나만 달라져도 바뀝니다.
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
# 서빙 프로세스가 하는 일: 모델을 한 번만 불러오고, 요청이 올 때마다 답합니다.
# 클래스(class)는 데이터(모델과 모델 카드)와 그것을 쓰는 함수들을 한 묶음으로 만든 것입니다.
# __init__은 서비스를 만들 때 한 번 실행되고, predict는 요청마다 실행됩니다.
class ModelService:
    def __init__(self, folder):
        self.model = joblib.load(folder / "model.joblib")
        self.meta = json.loads((folder / "meta.json").read_text())

    def predict(self, request: dict) -> dict:
        # 검사 1: 모델에 필요한 특징이 요청에 모두 들어 있어야 합니다.
        missing = [f for f in self.meta["features"] if f not in request]
        if missing:
            return {"error": f"missing features: {missing}"}
        # 값을 학습할 때와 같은 순서로 놓습니다. 한 행, 다섯 열입니다.
        x = np.array([[float(request[f]) for f in self.meta["features"]]])
        # 검사 2: 학습 때 본 범위를 벗어난 값은 수상합니다. 말없이 추측하지 말고 경고합니다.
        warnings = [f for j, f in enumerate(self.meta["features"])
                    if not self.meta["feature_ranges"][f][0] <= x[0, j] <= self.meta["feature_ranges"][f][1]]
        # 예측: 두 클래스의 확률을 구하고 더 큰 쪽을 고릅니다.
        p = self.model.predict_proba(x)[0]
        label = self.meta["classes"][str(int(p.argmax()))]
        # 어느 모델 버전이 답했는지 항상 함께 알려 줍니다.
        result = {"prediction": label, "confidence": round(float(p.max()), 3),
                  "model": f"{self.meta['name']}:{self.meta['version']}"}
        if warnings:
            result["warning"] = f"outside the training range: {warnings}"
        return result


# %%
# 서비스를 시작하고 요청 세 개를 보냅니다. 정상 요청, 빠진 값이 있는 요청,
# 그리고 "worst area" 값이 터무니없이 큰 요청입니다.
service = ModelService(out)
typical = dict(zip(FEATURES, X_test[0]))
print("request 1:", service.predict(typical))
print("request 2:", service.predict({"mean radius": 14.1}))
odd = dict(typical, **{"worst area": 9000.0})
print("request 3:", service.predict(odd))

# %%
# 실제 서비스에서는 같은 클래스가 HTTP 엔드포인트(FastAPI, Flask)나 배치 작업 뒤에 놓입니다.
# 레지스트리 폴더 덕분에 몇 달 뒤에도 "이 예측은 어느 모델이 했나요?"에 답할 수 있고,
# 저장해 둔 특징 범위는 드리프트에 대한 첫 번째 방어선입니다(다음 예제).
# 해 보기: 특징 30개로 학습한 "v2" 폴더를 추가하고, 서비스가 이름으로 버전을 고르게 해 보세요.
