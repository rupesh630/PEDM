"""Email classification CLI and inference helper for Phishing Email Detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib

from src.features import analyze_email_features
from src.train import DEFAULT_MODEL_PATH


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the trained Scikit-learn phishing detection pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python -m src.train' first."
        )
    return joblib.load(model_path)


def classify_email(text: str, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Classify an email as 'Phishing' or 'Safe' with confidence and feature analysis."""
    pipeline = load_model(model_path)
    label = str(pipeline.predict([text])[0])

    confidence: float | None = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
        classes = list(pipeline.classes_)
        confidence = float(probs[classes.index(label)])

    analysis = analyze_email_features(text)
    return {
        "label": label,
        "confidence": confidence,
        "analysis": analysis,
    }


def format_prediction(result: dict[str, Any]) -> str:
    """Format classification result and feature breakdown for terminal display."""
    label = result["label"]
    confidence = result["confidence"]
    analysis = result["analysis"]
    nums = analysis["numeric_features"]

    lines = [
        f"Classification : {label}",
        f"Confidence     : {confidence:.2%}" if confidence is not None else "Confidence     : N/A",
        f"URLs Found     : {analysis['urls'] or 'None'}",
        f"Keyword Hits   : {analysis['matched_keywords'] or 'None'}",
        (
            "URL Indicators : "
            f"ip_url={nums['has_ip_url']}, "
            f"non_https={nums['non_https_url_count']}, "
            f"suspicious_tld={nums['suspicious_tld_count']}, "
            f"shortener={nums['shortener_url_count']}"
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe.")
    parser.add_argument("--text", type=str, help="Full email text (subject + body).")
    parser.add_argument("--subject", type=str, default="", help="Email subject.")
    parser.add_argument("--body", type=str, default="", help="Email body.")
    parser.add_argument("--file", type=Path, help="Path to a text file containing an email.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained model.")
    args = parser.parse_args()

    if args.file:
        email_text = args.file.read_text(encoding="utf-8")
    elif args.text:
        email_text = args.text
    elif args.subject or args.body:
        email_text = f"{args.subject}\n{args.body}".strip()
    else:
        print("Enter email text (press Ctrl+Z then Enter on Windows, or Ctrl+D on Linux/macOS, to finish):")
        lines = []
        while True:
            try:
                lines.append(input())
            except EOFError:
                break
        email_text = "\n".join(lines).strip()

    if not email_text:
        raise SystemExit("No email text provided.")

    result = classify_email(email_text, model_path=args.model)
    print("\n" + format_prediction(result))


if __name__ == "__main__":
    main()
