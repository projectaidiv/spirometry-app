"""تدريب الموديل: شغّله مرة واحدة بالأمر  python train_model.py

1) بيولّد داتا تجريبية (Synthetic) على أساس معايير ATS/ERS المبسطة.
2) بيدرّب RandomForest.
3) بيقيّمه على داتا اختبار منفصلة، وبيحفظ الموديل والنتائج.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split

from config import CLASSES, FEATURES
from spiro_core import predicted_values, rule_pattern

SEED = 42
N_PER_CLASS = 1200
rng = np.random.default_rng(SEED)
BASE = Path(__file__).parent


def make_person():
    male = bool(rng.integers(0, 2))
    age = float(rng.uniform(18, 80))
    height = float(np.clip(rng.normal(174 if male else 161, 7 if male else 6), 145, 200))
    return male, age, height


def make_case(label):
    male, age, height = make_person()
    fev1_pred, fvc_pred = predicted_values(male, age, height)

    if label == "normal":
        fvc_pct = np.clip(rng.normal(100, 11), 82, 125)
        ratio = np.clip(rng.normal(0.82, 0.045), 0.71, 0.95)
    elif label == "obstructive":
        fvc_pct = np.clip(rng.normal(92, 13), 65, 120)
        ratio = rng.uniform(0.35, 0.69)
    else:  # restrictive
        fvc_pct = rng.uniform(35, 78)
        ratio = np.clip(rng.normal(0.86, 0.05), 0.71, 0.98)

    # "ضوضاء قياس" صغيرة عشان الحدود بين الأنماط تبقى مش حادة زي الواقع
    ratio = float(np.clip(ratio + rng.normal(0, 0.02), 0.25, 0.99))
    fvc_pct = float(np.clip(fvc_pct + rng.normal(0, 3), 25, 135))

    fvc = fvc_pred * fvc_pct / 100
    fev1 = fvc * ratio
    return {
        "male": int(male), "age": round(age, 1), "height": round(height, 1),
        "fev1": round(fev1, 2), "fvc": round(fvc, 2),
        "ratio": round(fev1 / fvc, 3),
        "fev1_pct": round(100 * fev1 / fev1_pred, 1),
        "fvc_pct": round(100 * fvc / fvc_pred, 1),
        "label": label,
    }


def main():
    rows = [make_case(c) for c in CLASSES for _ in range(N_PER_CLASS)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    (BASE / "data").mkdir(exist_ok=True)
    df.to_csv(BASE / "data" / "spirometry_synthetic.csv", index=False)

    X, y = df[FEATURES], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=8, random_state=SEED, n_jobs=-1
    )
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    cv = cross_val_score(model, X_tr, y_tr, cv=5).mean()
    rule_pred = [rule_pattern(r, f) for r, f in zip(X_te["ratio"], X_te["fvc_pct"])]
    rule_acc = accuracy_score(y_te, rule_pred)

    results = {
        "n_samples": len(df),
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "test_accuracy": round(float(acc), 4),
        "cv_accuracy_5fold": round(float(cv), 4),
        "rule_only_accuracy": round(float(rule_acc), 4),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=CLASSES).tolist(),
        "classes": CLASSES,
        "classification_report": classification_report(y_te, pred, output_dict=True),
        "feature_importance": dict(zip(FEATURES, [round(float(v), 4) for v in model.feature_importances_])),
    }
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump(model, BASE / "model" / "spiro_model.joblib")
    with open(BASE / "model" / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Test accuracy : {acc * 100:.2f}%")
    print(f"CV accuracy   : {cv * 100:.2f}%")
    print(f"Rule-only acc : {rule_acc * 100:.2f}%")
    print(classification_report(y_te, pred))
    print("Feature importance:", results["feature_importance"])


if __name__ == "__main__":
    main()
