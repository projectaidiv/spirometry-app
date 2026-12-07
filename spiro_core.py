"""المنطق الأساسي: القيم المتوقعة + تجهيز المدخلات + تحميل الموديل + التنبؤ.

مفيش أي واجهة هنا (ملف Python عادي)، عشان نقدر نختبره لوحده.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import CLASSES, FEATURES, FVC_PCT_CUTOFF, RATIO_CUTOFF

MODEL_PATH = Path(__file__).parent / "model" / "spiro_model.joblib"


# ---------------- القيم المتوقعة (Predicted) ----------------
def predicted_values(male: bool, age: float, height_cm: float):
    """معادلات خطية تقريبية (على طريقة Morris) للأغراض التعليمية.

    القيم الحقيقية في المستشفيات بتستخدم معادلات مرجعية أدق (GLI مثلًا).
    """
    if male:
        fev1 = 0.0414 * height_cm - 0.0244 * age - 2.190
        fvc = 0.0600 * height_cm - 0.0214 * age - 4.650
    else:
        fev1 = 0.0342 * height_cm - 0.0255 * age - 1.578
        fvc = 0.0491 * height_cm - 0.0216 * age - 3.590
    return max(fev1, 0.3), max(fvc, 0.4)


# ---------------- تجهيز المدخلات ----------------
def validate(fev1, fvc):
    """يرجع رسالة خطأ (نص) أو None لو المدخلات منطقية."""
    if fev1 > fvc:
        return "fev_gt_fvc"
    if fev1 / fvc > 1.0:
        return "ratio_gt_1"
    return None


def build_inputs(male: bool, age: float, height: float, fev1: float, fvc: float) -> dict:
    fev1_pred, fvc_pred = predicted_values(male, age, height)
    return {
        "male": male, "age": age, "height": height, "fev1": fev1, "fvc": fvc,
        "ratio": fev1 / fvc,
        "fev1_pred": fev1_pred, "fvc_pred": fvc_pred,
        "fev1_pct": 100 * fev1 / fev1_pred,
        "fvc_pct": 100 * fvc / fvc_pred,
    }


def to_feature_row(d: dict) -> pd.DataFrame:
    values = {**d, "male": 1.0 if d["male"] else 0.0}
    return pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)


# ---------------- القاعدة المرجعية (للمقارنة مع الموديل) ----------------
def rule_pattern(ratio: float, fvc_pct: float) -> str:
    if ratio < RATIO_CUTOFF:
        return "obstructive"
    if fvc_pct < FVC_PCT_CUTOFF:
        return "restrictive"
    return "normal"


# ---------------- الموديل ----------------
def model_exists() -> bool:
    return MODEL_PATH.exists()


def load_model():
    return joblib.load(MODEL_PATH)


def predict(model, d: dict) -> dict:
    """يرجع احتمال كل نمط + النمط الأعلى."""
    probs = model.predict_proba(to_feature_row(d))[0]
    result = {c: float(p) for c, p in zip(model.classes_, probs)}
    # نرتّبهم بنفس ترتيب CLASSES عشان العرض
    result = {c: result.get(c, 0.0) for c in CLASSES}
    top = max(result, key=result.get)
    return {"probs": result, "top": top, "confidence": result[top]}
