"""Синтетический датасет оттока клиентов (детерминированный, без внешних источников).

Датасет имитирует телеком-компанию: 30 признаков, смешанные типы, пропуски,
дисбаланс классов ~20%. Целевая переменная — `churn` (1 — клиент ушёл).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.core.config import get_settings
from backend.utils.logging import get_logger

logger = get_logger(__name__)

CONTRACT_TYPES = ("month-to-month", "one_year", "two_year")
PAYMENT_METHODS = ("electronic_check", "bank_transfer", "credit_card", "mailed_check")
REGIONS = ("north", "south", "east", "west", "central")
CHANNELS = ("web", "mobile_app", "partner", "retail")
YES_NO = ("yes", "no")


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def generate_churn_dataframe(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(42, 13, rows), 18, 82).round().astype(int)
    tenure = np.clip(rng.gamma(2.2, 11.0, rows), 1, 84).round().astype(int)
    contract = rng.choice(CONTRACT_TYPES, rows, p=[0.55, 0.27, 0.18])
    payment = rng.choice(PAYMENT_METHODS, rows, p=[0.38, 0.24, 0.27, 0.11])
    paperless = rng.choice(YES_NO, rows, p=[0.58, 0.42])
    auto_pay = np.where(
        np.isin(payment, ["bank_transfer", "credit_card"]),
        rng.choice(YES_NO, rows, p=[0.82, 0.18]),
        rng.choice(YES_NO, rows, p=[0.22, 0.78]),
    )
    international = rng.choice(YES_NO, rows, p=[0.12, 0.88])
    tech_support = rng.choice(YES_NO, rows, p=[0.35, 0.65])
    online_security = rng.choice(YES_NO, rows, p=[0.38, 0.62])
    device_protection = rng.choice(YES_NO, rows, p=[0.42, 0.58])
    streaming_tv = rng.choice(YES_NO, rows, p=[0.47, 0.53])
    streaming_movies = rng.choice(YES_NO, rows, p=[0.49, 0.51])
    region = rng.choice(REGIONS, rows, p=[0.24, 0.21, 0.19, 0.2, 0.16])
    channel = rng.choice(CHANNELS, rows, p=[0.4, 0.3, 0.18, 0.12])

    base_monthly = 22 + rng.gamma(2.0, 18.0, rows)
    service_count = (
        (tech_support == "yes").astype(int)
        + (online_security == "yes").astype(int)
        + (device_protection == "yes").astype(int)
        + (streaming_tv == "yes").astype(int)
        + (streaming_movies == "yes").astype(int)
        + (international == "yes").astype(int)
    )
    monthly = np.clip(base_monthly + 4.5 * service_count + rng.normal(0, 6, rows), 18, 160).round(2)
    total = np.clip(monthly * tenure * rng.uniform(0.92, 1.06, rows), 20, None).round(2)
    avg_usage_gb = np.clip(rng.gamma(2.4, 8.0, rows) + 0.08 * service_count, 0.2, None).round(2)
    call_minutes = np.clip(rng.gamma(2.0, 55.0, rows), 0, None).round(1)
    support_calls = np.clip(rng.poisson(np.where(tenure < 12, 2.1, 1.1)), 0, 12)
    late_payments = np.clip(rng.poisson(0.55 + 0.5 * (payment == "electronic_check")), 0, 10)
    overage_count = np.clip(rng.poisson(0.7), 0, 15)
    satisfaction = np.clip(rng.normal(6.7, 2.1, rows), 0, 10).round(1)
    nps = np.clip(np.round(satisfaction * 1.1 + rng.normal(0, 1.8, rows) - 1), 0, 10).astype(int)
    last_login = np.clip(rng.exponential(9.0, rows) + support_calls, 0, 120).round().astype(int)
    referrals = np.clip(rng.poisson(0.8), 0, 10)
    discount = np.where(
        contract == "two_year",
        rng.choice([0.0, 0.05, 0.1], rows, p=[0.3, 0.4, 0.3]),
        np.where(contract == "one_year", rng.choice([0.0, 0.05], rows, p=[0.62, 0.38]), 0.0),
    )
    credit_score = np.clip(rng.normal(680, 70, rows), 300, 850).round().astype(int)

    latent = (
        -2.45
        - 0.078 * (tenure - 30)
        + 1.45 * (contract == "month-to-month")
        + 0.38 * (contract == "one_year")
        + 0.5 * (payment == "electronic_check")
        + 0.29 * support_calls
        + 0.33 * late_payments
        + 0.012 * (monthly - 70)
        - 0.45 * (tech_support == "yes")
        - 0.20 * (online_security == "yes")
        - 0.45 * (auto_pay == "yes")
        - 0.75 * (satisfaction - 6.7) / 2.0
        - 0.04 * referrals
        + 0.010 * last_login
        + 0.0009 * (credit_score - 680)
        - 0.7 * discount
        + 0.25 * (international == "yes")
        + rng.normal(0, 0.30, rows)
    )
    probability = _sigmoid(latent)
    churn = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(1, rows + 1)],
            "age": age,
            "tenure_months": tenure,
            "contract_type": contract,
            "payment_method": payment,
            "monthly_charges": monthly,
            "total_charges": total,
            "num_services": service_count,
            "avg_monthly_usage_gb": avg_usage_gb,
            "avg_call_minutes": call_minutes,
            "support_calls": support_calls,
            "late_payments": late_payments,
            "data_overage_count": overage_count,
            "satisfaction_score": satisfaction,
            "nps_score": nps,
            "last_login_days_ago": last_login,
            "referrals": referrals,
            "discount_rate": discount,
            "credit_score": credit_score,
            "paperless_billing": paperless,
            "auto_pay": auto_pay,
            "international_plan": international,
            "tech_support": tech_support,
            "online_security": online_security,
            "device_protection": device_protection,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "region": region,
            "signup_channel": channel,
            "churn": churn,
        }
    )

    # Пропуски, как в реальных CRM-выгрузках (не более 8%).
    for column, share in {
        "total_charges": 0.035,
        "avg_monthly_usage_gb": 0.05,
        "satisfaction_score": 0.075,
        "nps_score": 0.06,
        "credit_score": 0.03,
        "region": 0.02,
    }.items():
        mask = rng.random(rows) < share
        frame.loc[mask, column] = np.nan

    return frame


def ensure_sample_dataset(path: Optional[Path] = None, rows: int = 5000, seed: int = 42) -> Path:
    settings = get_settings()
    target = Path(path) if path else settings.sample_dataset
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_churn_dataframe(rows=rows, seed=seed)
    frame.to_csv(target, index=False)
    logger.info(
        "synthetic_dataset_created",
        extra={"extra_fields": {"path": str(target), "rows": len(frame), "churn_rate": float(frame["churn"].mean())}},
    )
    return target
