# """
# main.py  —  Finger Image Quality Assessment API
# ────────────────────────────────────────────────
# Run:
#     uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Test:
#     curl -X POST http://localhost:8000/predict \
#          -H "Content-Type: application/json" \
#          -d '{"focus": 25.5, "illumination": 140.0, "coverage": 55.0}'
# """

# import json
# from pathlib import Path
# from typing  import List

# import joblib
# import numpy as np
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel, Field

# # ── Load artefacts ─────────────────────────────────────────────────────────
# # model.pkl and scaler.pkl sit next to this file (or in ../ml_pipeline/)
# _BASE = Path(__file__).parent
# # Try same folder first, then sibling ml_pipeline folder
# _ML   = _BASE if (_BASE / "model.pkl").exists() else _BASE.parent / "ml_pipeline"

# model      = joblib.load(_ML / "model.pkl")
# scaler     = joblib.load(_ML / "scaler.pkl")
# thresholds = json.loads((_ML / "thresholds.json").read_text())

# # ── App ────────────────────────────────────────────────────────────────────
# app = FastAPI(
#     title       = "Finger Quality API",
#     description = "ML-powered PASS/FAIL for finger images captured in Flutter.",
#     version     = "1.0.0",
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins  = ["*"],   # tighten this in production
#     allow_methods  = ["*"],
#     allow_headers  = ["*"],
# )

# # ── Schemas ────────────────────────────────────────────────────────────────

# class PredictRequest(BaseModel):
#     # These match the variable names already in camera_screen.dart
#     focus        : float = Field(..., ge=0,   description="Laplacian mean-absolute value (dart: lapSum/count)")
#     illumination : float = Field(..., ge=0,   le=255, description="Mean grayscale brightness 0-255")
#     coverage     : float = Field(..., ge=0,   le=100, description="Skin pixel % in centre crop")

# class FeatureFeedback(BaseModel):
#     value  : float
#     passed : bool
#     hint   : str   # shown directly in Flutter UI

# class PredictResponse(BaseModel):
#     result     : str   # "PASS" or "FAIL"
#     confidence : float # 0.0–1.0   (probability of the predicted class)
#     score      : int   # 0–100  (matches your existing overallScore display)
#     focus      : FeatureFeedback
#     illumination: FeatureFeedback
#     coverage   : FeatureFeedback

# # ── Core logic ─────────────────────────────────────────────────────────────

# def _feedback(value: float, passed: bool, feature: str) -> FeatureFeedback:
#     t = thresholds
#     hints = {
#         "focus": (
#             "Sharp image ✅" if passed
#             else f"Image is blurry — hold still (score: {value:.1f}, need > {t['focus_min']})"
#         ),
#         "illumination": (
#             "Good lighting ✅" if passed
#             else (
#                 f"Too dark — add more light (brightness: {value:.0f})"
#                 if value < t["illum_min"]
#                 else f"Overexposed — reduce light (brightness: {value:.0f})"
#             )
#         ),
#         "coverage": (
#             "Finger well-centred ✅" if passed
#             else f"Centre your finger in the circle (coverage: {value:.0f}%, need > {t['coverage_min']}%)"
#         ),
#     }
#     return FeatureFeedback(value=round(value, 2), passed=passed, hint=hints[feature])


# def _ml_score(focus: float, illum: float, cover: float) -> int:
#     """
#     Converts ML probabilities to a 0-100 score that replaces
#     _calculateOverallScore() in camera_screen.dart.
#     """
#     features = np.array([[focus, illum, cover]])
#     scaled   = scaler.transform(features)
#     pass_prob = float(model.predict_proba(scaled)[0][1])
#     # scale 0-100 and nudge toward human-readable buckets
#     return min(100, max(0, round(pass_prob * 100)))


# def _predict(req: PredictRequest) -> PredictResponse:
#     t = thresholds
#     focus_ok  = req.focus        >  t["focus_min"]
#     illum_ok  = t["illum_min"]   <  req.illumination < t["illum_max"]
#     cover_ok  = req.coverage     >  t["coverage_min"]

#     features   = np.array([[req.focus, req.illumination, req.coverage]])
#     scaled     = scaler.transform(features)
#     proba      = model.predict_proba(scaled)[0]   # [fail_prob, pass_prob]
#     pred       = int(model.predict(scaled)[0])

#     result     = "PASS" if pred == 1 else "FAIL"
#     confidence = round(float(proba[pred]), 4)
#     score      = round(float(proba[1]) * 100)     # 0-100

#     return PredictResponse(
#         result      = result,
#         confidence  = confidence,
#         score       = score,
#         focus       = _feedback(req.focus,        focus_ok,  "focus"),
#         illumination= _feedback(req.illumination, illum_ok,  "illumination"),
#         coverage    = _feedback(req.coverage,     cover_ok,  "coverage"),
#     )

# # ── Endpoints ──────────────────────────────────────────────────────────────

# @app.get("/health")
# def health():
#     return {
#         "status"  : "ok",
#         "accuracy": thresholds["model_acc"],
#         "auc"     : thresholds["model_auc"],
#     }


# @app.post("/predict", response_model=PredictResponse)
# def predict(req: PredictRequest):
#     try:
#         return _predict(req)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# class BatchRequest(BaseModel):
#     images: List[PredictRequest]

# @app.post("/batch-predict")
# def batch_predict(req: BatchRequest):
#     if not req.images or len(req.images) > 50:
#         raise HTTPException(400, "Send 1–50 images per batch")
#     results = [_predict(img) for img in req.images]
#     return {
#         "predictions": results,
#         "total"      : len(results),
#         "pass_count" : sum(1 for r in results if r.result == "PASS"),
#     }

"""
FastAPI server for Finger Image Quality Assessment.

HOW TO RUN:
    py -3.11 -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import json
import joblib
import numpy as np
from pathlib  import Path
from fastapi  import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Load model files ────────────────────────────────────────────────────────
HERE       = Path(__file__).parent
model      = joblib.load(HERE / "model.pkl")
scaler     = joblib.load(HERE / "scaler.pkl")
thresholds = json.loads((HERE / "thresholds.json").read_text())

app = FastAPI(
    title       = "Finger Quality API",
    description = "Predicts PASS or FAIL for a finger image.",
    version     = "2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Real-world thresholds (calibrated from actual phone captures) ───────────
# Focus: your phone's Laplacian score for a sharp image is typically 15–80.
# Score of 3.8 = genuinely blurry. Score of 15+ = acceptable sharpness.
# We use 8.0 as minimum — low enough to not reject good images, high enough
# to reject truly blurry ones.
FOCUS_MIN_REAL   = 8.0    # was 12.0 — relaxed for real phone images
ILLUM_MIN_REAL   = 60.0   # was 70.0 — slightly relaxed
ILLUM_MAX_REAL   = 230.0  # was 220.0 — slightly relaxed
COVERAGE_MIN_REAL= 25.0   # was 20.0 — tightened slightly

# ── Hard rules that ALWAYS force FAIL regardless of ML model ───────────────
# These cannot be overridden by the ML model.
# If coverage < this value, there is NO finger in frame — always FAIL.
COVERAGE_HARD_FAIL = 15.0   # below this = definitely no finger


# ── Schemas ─────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    focus        : float = Field(..., ge=0)
    illumination : float = Field(..., ge=0, le=255)
    coverage     : float = Field(..., ge=0, le=100)

class FeatureDetail(BaseModel):
    value  : float
    passed : bool
    hint   : str

class PredictResponse(BaseModel):
    result      : str    # "PASS" or "FAIL"
    confidence  : float  # 0.0–1.0
    score       : int    # 0–100
    focus       : FeatureDetail
    illumination: FeatureDetail
    coverage    : FeatureDetail
    hard_fail   : bool   # true = no finger detected, forced FAIL


# ── Feature feedback builder ────────────────────────────────────────────────
def _make_detail(name: str, value: float, passed: bool) -> FeatureDetail:
    if name == "focus":
        if passed:
            hint = "Sharp image ✅"
        else:
            hint = f"Image is blurry — hold your phone very still (score: {value:.1f})"
    elif name == "illumination":
        if passed:
            hint = "Good lighting ✅"
        elif value < ILLUM_MIN_REAL:
            hint = f"Too dark — move to a brighter area (brightness: {value:.0f})"
        else:
            hint = f"Overexposed — reduce direct light (brightness: {value:.0f})"
    else:  # coverage
        if passed:
            hint = "Finger well-centred ✅"
        elif value < COVERAGE_HARD_FAIL:
            hint = "No finger detected — place your finger inside the circle"
        else:
            hint = f"Centre your finger fully inside the circle (coverage: {value:.0f}%)"
    return FeatureDetail(value=round(value, 2), passed=passed, hint=hint)


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_accuracy": thresholds["model_acc"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        # ── Step 1: Hard block — no finger in frame ─────────────────────────
        # If coverage is extremely low, no ML model needed — force FAIL.
        if req.coverage < COVERAGE_HARD_FAIL:
            return PredictResponse(
                result      = "FAIL",
                confidence  = 1.0,
                score       = 0,
                hard_fail   = True,
                focus       = _make_detail("focus",        req.focus,        False),
                illumination= _make_detail("illumination", req.illumination,
                              ILLUM_MIN_REAL < req.illumination < ILLUM_MAX_REAL),
                coverage    = _make_detail("coverage",     req.coverage,     False),
            )

        # ── Step 2: Per-feature checks with real-world thresholds ───────────
        focus_ok  = req.focus        >  FOCUS_MIN_REAL
        illum_ok  = ILLUM_MIN_REAL   <  req.illumination  <  ILLUM_MAX_REAL
        cover_ok  = req.coverage     >  COVERAGE_MIN_REAL

        # ── Step 3: ML model prediction ─────────────────────────────────────
        X     = np.array([[req.focus, req.illumination, req.coverage]])
        X_sc  = scaler.transform(X)
        proba = model.predict_proba(X_sc)[0]   # [fail_prob, pass_prob]
        ml_pred = int(model.predict(X_sc)[0])  # 0 = FAIL, 1 = PASS

        # ── Step 4: Combined decision ────────────────────────────────────────
        # ML model PLUS hard rules:
        # - If illumination is bad → always FAIL (lighting is critical)
        # - If coverage is low → always FAIL (no finger)
        # - Otherwise trust the ML model
        if not illum_ok or not cover_ok:
            final_result = "FAIL"
            confidence   = round(float(proba[0]), 4)  # fail confidence
            score        = round(float(proba[1]) * 100)
        else:
            final_result = "PASS" if ml_pred == 1 else "FAIL"
            confidence   = round(float(proba[ml_pred]), 4)
            score        = round(float(proba[1]) * 100)

        return PredictResponse(
            result      = final_result,
            confidence  = confidence,
            score       = score,
            hard_fail   = False,
            focus       = _make_detail("focus",        req.focus,        focus_ok),
            illumination= _make_detail("illumination", req.illumination, illum_ok),
            coverage    = _make_detail("coverage",     req.coverage,     cover_ok),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))