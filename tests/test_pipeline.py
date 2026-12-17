"""Automated end-to-end tests for Phishing Email Detection Model."""

from __future__ import annotations

from pathlib import Path

from src.dataset import DEFAULT_DATASET_PATH, load_dataset
from src.features import analyze_email_features
from src.predict import classify_email
from src.train import train_and_evaluate


def test_dataset_loaded_and_balanced() -> None:
    df = load_dataset(DEFAULT_DATASET_PATH)
    assert len(df) >= 100
    assert set(df["label"].unique()) == {"Phishing", "Safe"}


def test_feature_extraction_detects_urls_and_keywords() -> None:
    phish_text = (
        "URGENT: Verify your bank password immediately at http://192.168.1.50/login.tk"
    )
    safe_text = (
        "Weekly sync notes are posted at https://docs.google.com/document/d/notes"
    )

    phish_feats = analyze_email_features(phish_text)
    safe_feats = analyze_email_features(safe_text)

    assert phish_feats["numeric_features"]["has_ip_url"] == 1
    assert phish_feats["numeric_features"]["non_https_url_count"] == 1
    assert phish_feats["numeric_features"]["keyword_hits"] >= 3
    assert "urgent" in phish_feats["matched_keywords"]

    assert safe_feats["numeric_features"]["has_ip_url"] == 0
    assert safe_feats["numeric_features"]["non_https_url_count"] == 0
    assert safe_feats["numeric_features"]["keyword_hits"] == 0


def test_training_and_prediction_end_to_end(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    cm_path = tmp_path / "cm.png"

    metrics = train_and_evaluate(
        dataset_path=DEFAULT_DATASET_PATH,
        model_path=model_path,
        cm_path=cm_path,
    )

    assert metrics["accuracy"] >= 0.90
    assert metrics["confusion_matrix"].shape == (2, 2)
    assert model_path.exists()
    assert cm_path.exists()

    phish_pred = classify_email(
        "URGENT: Your PayPal account is suspended! Click here to verify: http://paypal-verify.tk/login",
        model_path=model_path,
    )
    safe_pred = classify_email(
        "Hi team, here is the agenda for Friday's sprint review: https://github.com/org/repo/pull/10",
        model_path=model_path,
    )

    assert phish_pred["label"] == "Phishing"
    assert phish_pred["confidence"] is not None and phish_pred["confidence"] > 0.5
    assert safe_pred["label"] == "Safe"
    assert safe_pred["confidence"] is not None and safe_pred["confidence"] > 0.5
