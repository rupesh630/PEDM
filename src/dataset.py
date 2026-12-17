"""Dataset generation and loading utilities for Phishing Email Detection."""

from __future__ import annotations

import itertools
import random
from pathlib import Path

import pandas as pd

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "emails_dataset.csv"

PHISHING_TEMPLATES = [
    (
        "URGENT: Your {brand} account has been suspended",
        "Dear Customer, We detected unauthorized login attempts on your {brand} account. "
        "Your account is temporarily suspended. Verify your identity immediately within 24 hours "
        "or your account will be permanently closed. Click here to restore access: {url}",
    ),
    (
        "Action Required: Confirm your {brand} password now",
        "Security Alert! Someone tried to access your {brand} profile from an unknown device. "
        "Please update your password and confirm your billing details immediately: {url} "
        "Failure to verify will result in account termination.",
    ),
    (
        "Final Notice: Unpaid Invoice #{inv} - Immediate Payment Required",
        "Hello, Your payment for invoice #{inv} is overdue. To avoid late fees and service "
        "suspension, please review the attached statement and pay now via our secure portal: {url}",
    ),
    (
        "Congratulations! You won a ${amount} {brand} Gift Card",
        "You have been selected as today's lucky winner! Claim your ${amount} reward before it "
        "expires tonight. Enter your bank account or credit card details to cover shipping: {url}",
    ),
    (
        "IT Helpdesk: Mandatory Office365 Mailbox Quota Exceeded",
        "Warning: Your corporate mailbox has reached 99% capacity. Incoming emails will be blocked "
        "unless you upgrade your storage quota right now. Login with your credentials here: {url}",
    ),
    (
        "IRS Tax Refund Notification - Claim ${amount}",
        "After reviewing your tax filing, you are eligible for a refund of ${amount}. "
        "Submit your SSN and banking routing number using our verification form: {url}",
    ),
    (
        "Package Delivery Failed - Reschedule Now",
        "Your parcel could not be delivered due to an incomplete address. Confirm your home "
        "address and pay a $2.99 redelivery fee immediately: {url}",
    ),
    (
        "Wire Transfer Request - Confidential",
        "Hi, I am currently in a meeting and need you to process an urgent wire transfer of "
        "${amount} to a new vendor today. Do not call me, reply here or confirm at {url}",
    ),
    (
        "Security Warning: Unusual Sign-in Activity Detected",
        "We noticed a suspicious sign-in from Russia. If this was not you, secure your account "
        "and reset your PIN and password immediately: {url}",
    ),
    (
        "Your {brand} Subscription Payment Declined",
        "Your recent automatic billing failed. Update your credit card information within "
        "12 hours to prevent interruption of service. Click here to update: {url}",
    ),
]

PHISHING_BRANDS = ["PayPal", "Microsoft", "Amazon", "Chase Bank", "Netflix", "Apple ID", "DHL"]
PHISHING_URLS = [
    "http://192.168.10.45/login/verify",
    "http://45.133.1.99/secure-update",
    "http://paypal-security-verify.tk/signin",
    "http://microsoft-support-login.xyz/auth",
    "http://account-verify.amazon-billing.ml/confirm",
    "http://bit.ly/3xVerifyNow",
    "http://tinyurl.com/urgent-reset-99",
    "http://secure.login.chase-alerts.ru/update",
    "http://user@evil-phish-portal.top/login",
    "http://appleid-locked-support.ga/restore",
    "http://dhl-parcel-redelivery.cf/pay",
    "http://webmail-quota-upgrade.pw/owa",
]

SAFE_TEMPLATES = [
    (
        "Weekly Project Sync - Agenda & Notes",
        "Hi team, Attached are the notes from today's sprint planning meeting. "
        "Please review the action items before Thursday's standup. You can view the shared "
        "doc in our workspace: {url}",
    ),
    (
        "Your {brand} order confirmation #{inv}",
        "Thank you for your purchase with {brand}. Your order #{inv} is being prepared for "
        "shipment and will arrive in 3-5 business days. Track your order anytime in your account: {url}",
    ),
    (
        "Monthly Newsletter: Engineering & Product Updates",
        "Hello, Here is our monthly roundup of new features, bug fixes, and upcoming community "
        "events. Read the full release notes on our official blog: {url}",
    ),
    (
        "Reminder: Dentist Appointment Tomorrow at 10:00 AM",
        "Hi, This is a friendly reminder about your scheduled appointment tomorrow morning. "
        "If you need to reschedule, please call our front desk or visit our portal: {url}",
    ),
    (
        "Receipt for your {brand} subscription renewal",
        "Your monthly {brand} subscription has been renewed for $14.99. No action is needed "
        "from you. View your billing history in your settings page: {url}",
    ),
    (
        "Q4 Budget Review Meeting Invite",
        "Hi everyone, Let's meet on Friday at 2:00 PM in Conference Room B to finalize the Q4 "
        "budget numbers. Slides are available on the internal drive: {url}",
    ),
    (
        "Pull Request #142 merged into main",
        "Your pull request 'Add unit tests for feature extractor' passed all CI checks and has "
        "been merged into the main branch. View the commit diff here: {url}",
    ),
    (
        "Thank you for contacting {brand} Support",
        "Hi there, Your support ticket #{inv} has been resolved. Let us know if you have any "
        "additional questions by replying to this email or visiting our help center: {url}",
    ),
    (
        "Flight Itinerary Confirmation - Trip #{inv}",
        "Your upcoming flight is confirmed. Check-in opens 24 hours before departure. "
        "Review your boarding details and baggage allowance online: {url}",
    ),
    (
        "Team Lunch This Friday",
        "Hey everyone, We are organizing a team lunch this Friday at 12:30 PM at the downtown "
        "bistro. Please let me know if you have any dietary preferences.",
    ),
]

SAFE_BRANDS = ["Amazon", "Spotify", "GitHub", "Coursera", "Delta Airlines", "Notion", "Zoom"]
SAFE_URLS = [
    "https://github.com/org/repo/pull/142",
    "https://docs.google.com/document/d/sprint-notes",
    "https://www.amazon.com/gp/your-account/order-details",
    "https://support.spotify.com/article/billing",
    "https://www.coursera.org/learn/machine-learning",
    "https://www.delta.com/mytrips",
    "https://notion.so/team/q4-budget",
    "https://zoom.us/j/948271625",
]


def build_synthetic_dataset(n_per_class: int = 150, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced, realistic dataset of Phishing and Safe emails."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    phish_combos = list(itertools.product(PHISHING_TEMPLATES, PHISHING_BRANDS, PHISHING_URLS))
    rng.shuffle(phish_combos)
    for idx in range(n_per_class):
        (subj_t, body_t), brand, url = phish_combos[idx % len(phish_combos)]
        inv = str(rng.randint(10000, 99999))
        amount = str(rng.choice([250, 500, 1200, 3500, 4800]))
        subject = subj_t.format(brand=brand, inv=inv, amount=amount)
        body = body_t.format(brand=brand, inv=inv, amount=amount, url=url)
        rows.append(
            {
                "subject": subject,
                "body": body,
                "text": f"{subject}\n{body}",
                "label": "Phishing",
            }
        )

    safe_combos = list(itertools.product(SAFE_TEMPLATES, SAFE_BRANDS, SAFE_URLS))
    rng.shuffle(safe_combos)
    for idx in range(n_per_class):
        (subj_t, body_t), brand, url = safe_combos[idx % len(safe_combos)]
        inv = str(rng.randint(10000, 99999))
        subject = subj_t.format(brand=brand, inv=inv)
        body = body_t.format(brand=brand, inv=inv, url=url)
        rows.append(
            {
                "subject": subject,
                "body": body,
                "text": f"{subject}\n{body}",
                "label": "Safe",
            }
        )

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def save_dataset(df: pd.DataFrame, path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Save dataset DataFrame to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load an email dataset CSV, generating the default one if missing."""
    if not path.exists():
        df = build_synthetic_dataset()
        save_dataset(df, path)
        return df

    df = pd.read_csv(path)
    if "text" not in df.columns:
        if {"subject", "body"}.issubset(df.columns):
            df["text"] = df["subject"].fillna("") + "\n" + df["body"].fillna("")
        else:
            raise ValueError("Dataset CSV must contain a 'text' column or 'subject'+'body' columns.")
    if "label" not in df.columns:
        raise ValueError("Dataset CSV must contain a 'label' column ('Phishing' or 'Safe').")

    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    return df


if __name__ == "__main__":
    dataset = build_synthetic_dataset()
    out_path = save_dataset(dataset)
    print(f"Saved dataset to: {out_path}")
    print(f"Total rows: {len(dataset)}")
    print("Label distribution:")
    print(dataset["label"].value_counts().to_string())
