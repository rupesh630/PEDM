"""Feature extraction and email analysis for Phishing Email Detection."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

URL_REGEX = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
IP_HOST_REGEX = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".pw", ".ru", ".work", ".click"
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rb.gy"
}

PHISHING_KEYWORDS = [
    "urgent",
    "verify",
    "suspended",
    "immediately",
    "password",
    "account",
    "click here",
    "login",
    "confirm",
    "security alert",
    "unauthorized",
    "bank",
    "credit card",
    "wire transfer",
    "invoice",
    "overdue",
    "ssn",
    "expire",
    "declined",
    "winner",
    "gift card",
    "quota",
]

FEATURE_NAMES = [
    "url_count",
    "has_ip_url",
    "non_https_url_count",
    "suspicious_tld_count",
    "shortener_url_count",
    "at_in_url_count",
    "max_subdomains",
    "url_hyphen_count",
    "keyword_hits",
    "char_length",
    "word_count",
    "exclamation_count",
    "dollar_count",
    "uppercase_ratio",
]


def extract_urls(text: str) -> list[str]:
    """Extract all HTTP/HTTPS URLs from email text."""
    return URL_REGEX.findall(text or "")


def analyze_email_features(text: str) -> dict[str, Any]:
    """Extract and summarize URL and textual indicators for an email."""
    content = text or ""
    lowered = content.lower()
    urls = extract_urls(content)

    has_ip_url = 0
    non_https_url_count = 0
    suspicious_tld_count = 0
    shortener_url_count = 0
    at_in_url_count = 0
    max_subdomains = 0
    url_hyphen_count = 0

    for url in urls:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()

        if parsed.scheme.lower() != "https":
            non_https_url_count += 1
        if "@" in parsed.netloc:
            at_in_url_count += 1
        if host and IP_HOST_REGEX.match(host):
            has_ip_url = 1
        if any(host.endswith(tld) for tld in SUSPICIOUS_TLDS):
            suspicious_tld_count += 1
        if host in URL_SHORTENERS:
            shortener_url_count += 1
        if host:
            subdomain_dots = max(0, host.count(".") - 1)
            max_subdomains = max(max_subdomains, subdomain_dots)
            url_hyphen_count += host.count("-")

    matched_keywords = [kw for kw in PHISHING_KEYWORDS if kw in lowered]
    alpha_chars = [ch for ch in content if ch.isalpha()]
    uppercase_chars = sum(1 for ch in alpha_chars if ch.isupper())
    uppercase_ratio = uppercase_chars / len(alpha_chars) if alpha_chars else 0.0

    return {
        "urls": urls,
        "matched_keywords": matched_keywords,
        "numeric_features": {
            "url_count": len(urls),
            "has_ip_url": has_ip_url,
            "non_https_url_count": non_https_url_count,
            "suspicious_tld_count": suspicious_tld_count,
            "shortener_url_count": shortener_url_count,
            "at_in_url_count": at_in_url_count,
            "max_subdomains": max_subdomains,
            "url_hyphen_count": url_hyphen_count,
            "keyword_hits": len(matched_keywords),
            "char_length": len(content),
            "word_count": len(content.split()),
            "exclamation_count": content.count("!"),
            "dollar_count": content.count("$"),
            "uppercase_ratio": round(uppercase_ratio, 4),
        },
    }


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer converting raw email strings to numeric URL & text features."""

    def fit(self, X: Any, y: Any = None) -> "EmailFeatureExtractor":
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows = []
        for item in X:
            analysis = analyze_email_features(str(item))
            feats = analysis["numeric_features"]
            rows.append([feats[name] for name in FEATURE_NAMES])
        return np.asarray(rows, dtype=np.float64)


def build_feature_union() -> FeatureUnion:
    """Build combined TF-IDF + handcrafted URL/keyword feature union."""
    return FeatureUnion(
        transformer_list=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=3000,
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "email_stats",
                Pipeline(
                    steps=[
                        ("extractor", EmailFeatureExtractor()),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
        ]
    )


if __name__ == "__main__":
    sample_phish = (
        "URGENT: Your PayPal account is suspended! "
        "Verify your password immediately at http://192.168.1.10/login"
    )
    sample_safe = (
        "Weekly Project Sync: Please review the notes at "
        "https://docs.google.com/document/d/sprint-notes"
    )
    print("Phishing sample analysis:", analyze_email_features(sample_phish))
    print("Safe sample analysis:", analyze_email_features(sample_safe))
