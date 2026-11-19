"""Генерация базы знаний проекта (1000+ кейсов) без внешних источников.

Кейс описывает прошлый опыт обучения модели: профиль датасета (отпечаток),
выбранную модель, гиперпараметры, метрики и текстовое описание. Отпечаток
табличных кейсов совпадает по составу ключей с `TabularFeatureExtractor`,
поэтому его можно сравнивать с профилем нового датасета через PCA-эмбеддинг.
Временные ряды используют ключи `TimeseriesFeatureExtractor`.

Генерация детерминирована (`seed=42`) и не требует сети.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

NUMERIC_STATS = ("mean", "std", "min", "q25", "q50", "q75", "max", "missing", "skew", "kurt", "corr")
CATEGORICAL_STATS = ("cardinality", "missing", "entropy")
NUMERIC_BLOCK = 12
CATEGORICAL_BLOCK = 6

TABULAR_SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "Телеком",
        "target": "churn",
        "problem": "binary_classification",
        "models": ["fit_tabular_xgboost", "fit_random_forest", "fit_logistic_regression"],
        "rows": (3000, 12000),
        "numeric": (14, 20),
        "categorical": (4, 6),
        "positive": (0.18, 0.32),
        "notes": "отток абонентов с помесячной оплатой и услугами связи",
    },
    {
        "domain": "Банк",
        "target": "churn",
        "problem": "binary_classification",
        "models": ["fit_tabular_xgboost", "fit_logistic_regression", "fit_random_forest"],
        "rows": (5000, 20000),
        "numeric": (16, 22),
        "categorical": (3, 5),
        "positive": (0.08, 0.18),
        "notes": "отток клиентов розничного банка после снижения активности",
    },
    {
        "domain": "SaaS",
        "target": "churned",
        "problem": "binary_classification",
        "models": ["fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting"],
        "rows": (1200, 6000),
        "numeric": (10, 16),
        "categorical": (3, 5),
        "positive": (0.12, 0.24),
        "notes": "отток подписчиков облачного сервиса по продуктовым метрикам",
    },
    {
        "domain": "Страхование",
        "target": "lapse",
        "problem": "binary_classification",
        "models": ["fit_tabular_xgboost", "fit_random_forest", "fit_logistic_regression"],
        "rows": (4000, 15000),
        "numeric": (12, 18),
        "categorical": (4, 6),
        "positive": (0.1, 0.2),
        "notes": "прекращение действия страхового полиса до окончания срока",
    },
    {
        "domain": "Кредитный скоринг",
        "target": "default",
        "problem": "binary_classification",
        "models": ["fit_logistic_regression", "fit_tabular_xgboost", "fit_random_forest"],
        "rows": (8000, 30000),
        "numeric": (15, 22),
        "categorical": (3, 5),
        "positive": (0.04, 0.12),
        "notes": "вероятность дефолта заёмщика по кредитной истории",
    },
    {
        "domain": "Фрод-мониторинг",
        "target": "is_fraud",
        "problem": "binary_classification",
        "models": ["fit_tabular_xgboost", "fit_random_forest", "fit_gradient_boosting"],
        "rows": (10000, 50000),
        "numeric": (18, 24),
        "categorical": (2, 4),
        "positive": (0.01, 0.05),
        "notes": "обнаружение мошеннических транзакций при сильном дисбалансе",
    },
    {
        "domain": "Маркетинг",
        "target": "response",
        "problem": "binary_classification",
        "models": ["fit_logistic_regression", "fit_random_forest", "fit_tabular_xgboost"],
        "rows": (2000, 9000),
        "numeric": (8, 14),
        "categorical": (5, 7),
        "positive": (0.05, 0.15),
        "notes": "отклик клиента на маркетинговую кампанию",
    },
    {
        "domain": "Электронная коммерция",
        "target": "will_return",
        "problem": "binary_classification",
        "models": ["fit_random_forest", "fit_tabular_xgboost", "fit_gradient_boosting"],
        "rows": (3000, 12000),
        "numeric": (9, 15),
        "categorical": (4, 6),
        "positive": (0.08, 0.2),
        "notes": "вероятность возврата товара после покупки",
    },
    {
        "domain": "HR-аналитика",
        "target": "attrition",
        "problem": "binary_classification",
        "models": ["fit_logistic_regression", "fit_random_forest", "fit_tabular_xgboost"],
        "rows": (900, 5000),
        "numeric": (10, 16),
        "categorical": (4, 6),
        "positive": (0.1, 0.22),
        "notes": "риск увольнения сотрудника по опросу вовлечённости",
    },
    {
        "domain": "Образование",
        "target": "dropout",
        "problem": "binary_classification",
        "models": ["fit_logistic_regression", "fit_random_forest", "fit_gradient_boosting"],
        "rows": (800, 4000),
        "numeric": (8, 14),
        "categorical": (3, 5),
        "positive": (0.12, 0.3),
        "notes": "вероятность отчисления студента по академическим признакам",
    },
    {
        "domain": "Медицина",
        "target": "readmission",
        "problem": "binary_classification",
        "models": ["fit_logistic_regression", "fit_tabular_xgboost", "fit_random_forest"],
        "rows": (2500, 10000),
        "numeric": (14, 20),
        "categorical": (3, 5),
        "positive": (0.08, 0.16),
        "notes": "повторная госпитализация пациента в течение 30 дней",
    },
    {
        "domain": "Ритейл",
        "target": "purchase",
        "problem": "binary_classification",
        "models": ["fit_random_forest", "fit_tabular_xgboost", "fit_logistic_regression"],
        "rows": (5000, 20000),
        "numeric": (10, 16),
        "categorical": (5, 7),
        "positive": (0.1, 0.25),
        "notes": "совершение покупки в течение следующей недели",
    },
    {
        "domain": "Недвижимость",
        "target": "price",
        "problem": "regression",
        "models": ["fit_gradient_boosting", "fit_random_forest", "fit_tabular_xgboost"],
        "rows": (2000, 15000),
        "numeric": (14, 22),
        "categorical": (4, 6),
        "positive": (0.0, 0.0),
        "notes": "прогноз стоимости объекта недвижимости",
    },
    {
        "domain": "Логистика",
        "target": "delivery_days",
        "problem": "regression",
        "models": ["fit_gradient_boosting", "fit_tabular_xgboost", "fit_random_forest"],
        "rows": (4000, 25000),
        "numeric": (12, 18),
        "categorical": (4, 6),
        "positive": (0.0, 0.0),
        "notes": "прогноз срока доставки заказа",
    },
    {
        "domain": "Промышленность",
        "target": "energy_kwh",
        "problem": "regression",
        "models": ["fit_tabular_xgboost", "fit_gradient_boosting", "fit_random_forest"],
        "rows": (6000, 30000),
        "numeric": (16, 24),
        "categorical": (3, 5),
        "positive": (0.0, 0.0),
        "notes": "прогноз энергопотребления производственного участка",
    },
    {
        "domain": "Телеком",
        "target": "monthly_revenue",
        "problem": "regression",
        "models": ["fit_random_forest", "fit_gradient_boosting", "fit_tabular_xgboost"],
        "rows": (1500, 9000),
        "numeric": (10, 16),
        "categorical": (4, 6),
        "positive": (0.0, 0.0),
        "notes": "прогноз месячной выручки клиента",
    },
]

TIMESERIES_SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "Ритейл",
        "target": "sales",
        "freq": "D",
        "seasonality": (7, 7),
        "trend": (-0.02, 0.06),
        "notes": "дневные продажи с недельной сезонностью",
    },
    {
        "domain": "Энергетика",
        "target": "consumption_kwh",
        "freq": "H",
        "seasonality": (24, 24),
        "trend": (-0.01, 0.03),
        "notes": "почасовое потребление электроэнергии с суточной сезонностью",
    },
    {
        "domain": "Транспорт",
        "target": "passengers",
        "freq": "D",
        "seasonality": (7, 7),
        "trend": (0.0, 0.08),
        "notes": "пассажиропоток с недельной и годовой динамикой",
    },
    {
        "domain": "Финансы",
        "target": "volume",
        "freq": "B",
        "seasonality": (5, 5),
        "trend": (-0.03, 0.05),
        "notes": "объём торгов по рабочим дням",
    },
    {
        "domain": "Метеорология",
        "target": "temperature",
        "freq": "D",
        "seasonality": (365, 365),
        "trend": (-0.01, 0.02),
        "notes": "среднесуточная температура с годовой сезонностью",
    },
    {
        "domain": "Телеком",
        "target": "traffic_gb",
        "freq": "H",
        "seasonality": (24, 24),
        "trend": (0.0, 0.05),
        "notes": "сетевой трафик с суточным профилем нагрузки",
    },
]

TABULAR_MODEL_AUC = {
    "fit_logistic_regression": 0.825,
    "fit_random_forest": 0.855,
    "fit_gradient_boosting": 0.848,
    "fit_tabular_xgboost": 0.872,
}
TABULAR_MODEL_OVERFIT = {
    "fit_logistic_regression": -0.01,
    "fit_random_forest": 0.09,
    "fit_gradient_boosting": 0.06,
    "fit_tabular_xgboost": 0.03,
}


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _tabular_fingerprint(
    rng: np.random.Generator,
    rows: int,
    n_numeric: int,
    n_categorical: int,
    positive_rate: float,
    missing_rate: float,
    duplicates: float,
) -> dict[str, float]:
    features: dict[str, float] = {}
    correlations: list[float] = []
    for i in range(NUMERIC_BLOCK):
        prefix = f"num_{i:02d}"
        if i >= n_numeric:
            for stat in NUMERIC_STATS:
                features[f"{prefix}_{stat}"] = 0.0
            continue
        mean = float(rng.lognormal(mean=rng.uniform(2.0, 4.2), sigma=0.45))
        std = float(abs(rng.normal(mean * rng.uniform(0.15, 0.55), mean * 0.05)))
        minimum = mean - rng.uniform(2.0, 4.0) * std
        q25 = mean - rng.uniform(0.4, 0.9) * std
        median = mean + rng.normal(0, 0.12 * std)
        q75 = mean + rng.uniform(0.4, 0.9) * std
        maximum = mean + rng.uniform(2.0, 4.5) * std
        corr = float(rng.normal(0.12, 0.16))
        correlations.append(abs(corr))
        stats = {
            "mean": mean,
            "std": std,
            "min": minimum,
            "q25": q25,
            "q50": median,
            "q75": q75,
            "max": maximum,
            "missing": float(rng.beta(1.2, 18.0)) if missing_rate > 0 else 0.0,
            "skew": float(rng.normal(0.4, 0.7)),
            "kurt": float(rng.normal(1.8, 1.5)),
            "corr": corr,
        }
        for stat in NUMERIC_STATS:
            features[f"{prefix}_{stat}"] = round(float(stats[stat]), 6)

    for i in range(CATEGORICAL_BLOCK):
        prefix = f"cat_{i:02d}"
        if i >= n_categorical:
            features[f"{prefix}_cardinality"] = 0.0
            features[f"{prefix}_missing"] = 0.0
            features[f"{prefix}_entropy"] = 0.0
            continue
        uniqueness = int(rng.integers(2, 16))
        features[f"{prefix}_cardinality"] = round(min(uniqueness / 30.0, 1.0), 6)
        features[f"{prefix}_missing"] = round(float(rng.beta(1.0, 25.0)), 6)
        features[f"{prefix}_entropy"] = round(float(_clip(rng.normal(0.65, 0.18), 0.0, 1.0)), 6)

    class_entropy = 0.0
    if 0.0 < positive_rate < 1.0:
        probs = np.array([positive_rate, 1.0 - positive_rate])
        raw = float(-np.sum(probs * np.log2(probs)))
        class_entropy = raw / math.log2(2)

    features.update(
        {
            "global_rows_log10": round(math.log10(max(rows, 1)), 6),
            "global_features_norm": round(min(n_numeric + n_categorical / 20.0, 1.0), 6),
            "global_numeric_norm": round(min(n_numeric / 20.0, 1.0), 6),
            "global_categorical_norm": round(min(n_categorical / 20.0, 1.0), 6),
            "global_missing_rate": round(float(missing_rate), 6),
            "global_duplicate_rate": round(float(duplicates), 6),
            "global_positive_rate": round(float(positive_rate), 6),
            "global_class_entropy": round(class_entropy, 6),
            "global_mean_abs_corr": round(float(np.mean(correlations)) if correlations else 0.0, 6),
            "global_max_abs_corr": round(float(np.max(correlations)) if correlations else 0.0, 6),
        }
    )
    return {key: features[key] for key in sorted(features)}


def _timeseries_fingerprint(
    rng: np.random.Generator,
    length: int,
    trend: float,
    seasonality: float,
    mean: float,
    std: float,
) -> dict[str, float]:
    acf = [
        float(_clip(np.sign(trend) * (0.55 + rng.normal(0, 0.08)), -0.95, 0.95)),
        float(_clip(0.35 + 0.35 * seasonality + rng.normal(0, 0.06), -0.9, 0.95)),
        float(_clip(0.18 + 0.25 * seasonality + rng.normal(0, 0.07), -0.85, 0.9)),
    ]
    return {
        "length": float(length),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "trend": round(trend, 6),
        "seasonality_strength": round(seasonality, 6),
        "entropy": round(float(_clip(rng.normal(3.2, 0.40), 1.5, 4.5)), 6),
        "acf_1": round(acf[0], 6),
        "acf_2": round(acf[1], 6),
        "acf_3": round(acf[2], 6),
        "diff_std": round(std * rng.uniform(0.2, 0.7), 6),
    }


def _tabular_hyperparams(rng: np.random.Generator, model: str) -> dict[str, Any]:
    if model == "fit_logistic_regression":
        return {
            "C": float(rng.choice([0.1, 0.3, 0.5, 1.0, 2.0, 5.0])),
            "max_iter": int(rng.choice([1000, 1500, 2000])),
            "class_weight": "balanced",
            "threshold": round(float(rng.choice([0.35, 0.4, 0.45, 0.5])), 2),
        }
    if model == "fit_random_forest":
        return {
            "n_estimators": int(rng.choice([200, 300, 400, 500])),
            "max_depth": int(rng.choice([8, 10, 12, 16])),
            "min_samples_leaf": int(rng.choice([3, 5, 8])),
            "max_features": "sqrt",
            "class_weight": "balanced",
            "threshold": round(float(rng.choice([0.35, 0.4, 0.45, 0.5])), 2),
        }
    if model == "fit_tabular_xgboost":
        return {
            "n_estimators": int(rng.choice([150, 200, 250, 300])),
            "max_depth": int(rng.choice([3, 4, 5, 6])),
            "learning_rate": float(rng.choice([0.03, 0.05, 0.07, 0.09])),
            "subsample": float(rng.choice([0.8, 0.85, 0.9])),
            "colsample_bytree": float(rng.choice([0.8, 0.85, 0.9])),
            "reg_lambda": float(rng.choice([1.0, 2.0, 3.0, 5.0])),
            "threshold": round(float(rng.choice([0.35, 0.4, 0.45, 0.5])), 2),
        }
    return {
        "n_estimators": int(rng.choice([150, 200, 250])),
        "max_depth": int(rng.choice([2, 3, 4])),
        "learning_rate": float(rng.choice([0.05, 0.08, 0.1])),
        "min_samples_leaf": int(rng.choice([2, 4, 6])),
        "subsample": float(rng.choice([0.8, 0.9, 1.0])),
        "threshold": round(float(rng.choice([0.35, 0.4, 0.45, 0.5])), 2),
    }


def _tabular_metrics(
    rng: np.random.Generator,
    model: str,
    rows: int,
    n_numeric: int,
    n_categorical: int,
    positive_rate: float,
    missing_rate: float,
    problem: str,
) -> dict[str, float]:
    signal = float(_clip((n_numeric + n_categorical) / 24.0 + math.log10(max(rows, 10)) / 12.0, 0.35, 1.0))
    if problem == "regression":
        r2 = float(_clip(0.52 + 0.30 * signal + TABULAR_MODEL_AUC[model] * 0.12 + rng.normal(0, 0.04), 0.35, 0.94))
        mae = float(_clip(1.6 - 0.8 * signal + rng.normal(0, 0.15), 0.25, 3.5))
        rmse = float(mae * (1.18 + rng.uniform(0.05, 0.25)))
        mape = float(_clip(18.0 - 8.0 * signal + rng.normal(0, 3.0), 4.0, 35.0))
        return {
            "r2": round(r2, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4),
            "n_samples": int(rows),
            "overfit_gap": round(float(_clip(TABULAR_MODEL_OVERFIT[model] + rng.normal(0, 0.03), -0.08, 0.30)), 4),
        }
    auc = float(
        _clip(
            TABULAR_MODEL_AUC[model]
            + 0.10 * (signal - 0.6)
            - 0.35 * missing_rate
            + 0.05 * math.log10(max(rows, 10)) / 4.0
            + rng.normal(0, 0.018),
            0.60,
            0.975,
        )
    )
    f1 = float(
        _clip(
            auc - 0.11
            + 0.12 * (positive_rate - 0.12)
            - 0.10 * missing_rate
            + rng.normal(0, 0.015),
            0.35,
            0.93,
        )
    )
    accuracy = float(
        _clip(
            0.62 + 0.30 * auc - 0.10 * abs(positive_rate - 0.25) + rng.normal(0, 0.012),
            0.60,
            0.95,
        )
    )
    precision = float(_clip(f1 + rng.normal(0.015, 0.025), 0.3, 0.95))
    recall = float(_clip(f1 - rng.normal(0.015, 0.025), 0.3, 0.95))
    log_loss = float(_clip(0.78 - 0.55 * (auc - 0.6) + rng.normal(0, 0.02), 0.15, 0.75))
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "log_loss": round(log_loss, 4),
        "n_samples": int(rows),
        "overfit_gap": round(float(_clip(TABULAR_MODEL_OVERFIT[model] + rng.normal(0, 0.03), -0.08, 0.30)), 4),
    }


def _choose_tabular_model(
    rng: np.random.Generator, scenario: dict[str, Any], rows: int, features: int
) -> str:
    base = list(scenario["models"])
    if rows < 1500 or features < 8:
        weights = [0.55 if model == "fit_logistic_regression" else 0.2 for model in base]
    elif rows > 8000 or features > 20:
        weights = [0.5 if model == "fit_tabular_xgboost" else 0.25 for model in base]
    else:
        weights = [0.34, 0.33, 0.33][: len(base)]
    if any(model == "fit_logistic_regression" for model in base) and scenario["problem"] == "binary_classification":
        weights = [weight + 0.08 if model == "fit_logistic_regression" else weight for model, weight in zip(base, weights)]
    total = sum(weights)
    probabilities = [weight / total for weight in weights]
    return str(rng.choice(base, p=probabilities))


def generate_tabular_case(rng: np.random.Generator, index: int) -> dict[str, Any]:
    scenario = TABULAR_SCENARIOS[index % len(TABULAR_SCENARIOS)]
    rows = int(rng.integers(*scenario["rows"]))
    n_numeric = int(rng.integers(*scenario["numeric"]))
    n_categorical = int(rng.integers(*scenario["categorical"]))
    missing_rate = float(_clip(rng.beta(1.4, 22.0), 0.0, 0.16))
    duplicates = float(_clip(rng.beta(1.1, 60.0), 0.0, 0.05))
    positive_rate = float(rng.uniform(*scenario["positive"])) if scenario["problem"] != "regression" else 0.0
    fingerprint = _tabular_fingerprint(
        rng,
        rows=rows,
        n_numeric=n_numeric,
        n_categorical=n_categorical,
        positive_rate=positive_rate,
        missing_rate=missing_rate,
        duplicates=duplicates,
    )
    model = _choose_tabular_model(rng, scenario, rows, n_numeric + n_categorical)
    metrics = _tabular_metrics(
        rng,
        model=model,
        rows=rows,
        n_numeric=n_numeric,
        n_categorical=n_categorical,
        positive_rate=positive_rate,
        missing_rate=missing_rate,
        problem=scenario["problem"],
    )
    hyperparams = _tabular_hyperparams(rng, model)
    if scenario["problem"] == "regression":
        quality = f"R²={metrics['r2']:.3f}, RMSE={metrics['rmse']:.3f}"
    else:
        quality = f"F1={metrics['f1']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}"
    imbalance = (
        f", доля положительного класса {positive_rate:.1%}"
        if scenario["problem"] != "regression"
        else ""
    )
    description = (
        f"Кейс {index + 1:04d}: {scenario['domain']} — {scenario['notes']}. "
        f"Строк: {rows}, признаков: {n_numeric + n_categorical} "
        f"(числовых: {n_numeric}, категориальных: {n_categorical}), "
        f"пропуски: {missing_rate:.1%}{imbalance}. "
        f"Лучший результат показала модель {model} ({quality}), "
        f"разрыв обучения и теста {metrics['overfit_gap']:.3f}."
    )
    return {
        "case_id": f"kb-{index + 1:05d}",
        "task_type": "tabular",
        "problem_type": scenario["problem"],
        "features_json": fingerprint,
        "embedding_json": [],
        "best_model": model,
        "hyperparams_json": hyperparams,
        "metrics_json": metrics,
        "description": description,
        "target_column": scenario["target"],
    }


def _timeseries_metrics(
    rng: np.random.Generator, model: str, seasonality: float, length: int
) -> dict[str, float]:
    base_mape = {"fit_sarima": 9.0, "fit_ets": 10.5, "fit_ts_xgboost": 8.0}[model]
    mape = float(
        _clip(
            base_mape + 6.5 * (1.0 - seasonality) + 40.0 / max(length, 20) + rng.normal(0, 1.1),
            2.5,
            30.0,
        )
    )
    mae = float(_clip(mape * rng.uniform(0.6, 1.4), 0.3, 25.0))
    rmse = float(mae * rng.uniform(1.15, 1.7))
    smape = float(_clip(mape * rng.uniform(0.85, 1.05), 3.0, 32.0))
    mase = float(_clip(0.55 + mape / 45.0 + rng.normal(0, 0.05), 0.3, 1.6))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "smape": round(smape, 4),
        "mase": round(mase, 4),
        "n_samples": int(length),
    }


def generate_timeseries_case(rng: np.random.Generator, index: int, offset: int) -> dict[str, Any]:
    scenario = TIMESERIES_SCENARIOS[index % len(TIMESERIES_SCENARIOS)]
    length = int(rng.integers(400, 3000))
    trend = float(rng.uniform(*scenario["trend"]))
    seasonality = float(_clip(rng.uniform(0.25, 0.9), 0.1, 0.95))
    mean = float(abs(rng.normal(1200, 600)) + 50)
    std = float(mean * rng.uniform(0.08, 0.35))
    if seasonality > 0.55:
        model = str(rng.choice(["fit_sarima", "fit_ts_xgboost"], p=[0.6, 0.4]))
    elif length < 700:
        model = str(rng.choice(["fit_ets", "fit_sarima"], p=[0.65, 0.35]))
    else:
        model = str(rng.choice(["fit_ts_xgboost", "fit_sarima", "fit_ets"], p=[0.45, 0.35, 0.2]))
    fingerprint = _timeseries_fingerprint(
        rng, length=length, trend=trend, seasonality=seasonality, mean=mean, std=std
    )
    metrics = _timeseries_metrics(rng, model, seasonality, length)
    period = int(scenario["seasonality"][0])
    if model == "fit_sarima":
        hyperparams = {
            "order": [1, 1, 1],
            "seasonal_order": [1, 1, 1, period] if period <= 60 else [0, 0, 0, 0],
        }
    elif model == "fit_ets":
        hyperparams = {
            "trend": "add",
            "seasonal": "add" if period > 1 else None,
            "seasonal_periods": period if period > 1 else None,
            "damped_trend": bool(rng.integers(0, 2)),
        }
    else:
        hyperparams = {
            "lags": int(rng.choice([min(24, max(3, period)), max(3, min(period, 48))])),
            "n_estimators": int(rng.choice([200, 300, 400])),
            "max_depth": int(rng.choice([3, 4, 5])),
            "learning_rate": float(rng.choice([0.03, 0.05, 0.08])),
        }
    description = (
        f"Кейс {offset + index + 1:04d}: {scenario['domain']} — {scenario['notes']}. "
        f"Длина ряда: {length} наблюдений, частота {scenario['freq']}, "
        f"сезонность {period}, сила сезонности {seasonality:.2f}, тренд {trend:+.3f}. "
        f"Лучший результат показала модель {model} "
        f"(MAPE={metrics['mape']:.2f}%, MASE={metrics['mase']:.3f})."
    )
    return {
        "case_id": f"kb-{offset + index + 1:05d}",
        "task_type": "timeseries",
        "problem_type": "forecasting",
        "features_json": fingerprint,
        "embedding_json": [],
        "best_model": model,
        "hyperparams_json": hyperparams,
        "metrics_json": metrics,
        "description": description,
        "target_column": scenario["target"],
    }


def generate_knowledge_cases(
    count: int = 1200,
    seed: int = 42,
    tabular_share: float = 0.88,
) -> list[dict[str, Any]]:
    """Генерирует детерминированный набор кейсов базы знаний."""
    if count < 1:
        raise ValueError("Количество кейсов должно быть положительным")
    rng = np.random.default_rng(seed)
    tabular_count = int(round(count * tabular_share))
    tabular_count = max(0, min(count, tabular_count))
    cases: list[dict[str, Any]] = [
        generate_tabular_case(rng, index) for index in range(tabular_count)
    ]
    for index in range(count - tabular_count):
        cases.append(generate_timeseries_case(rng, index, offset=tabular_count))
    return cases


def knowledge_stats(cases: list[dict[str, Any]]) -> dict[str, Any]:
    models: dict[str, int] = {}
    task_types: dict[str, int] = {}
    for case in cases:
        models[case["best_model"]] = models.get(case["best_model"], 0) + 1
        task_types[case["task_type"]] = task_types.get(case["task_type"], 0) + 1
    return {"cases": len(cases), "task_types": task_types, "models": models}


if __name__ == "__main__":
    generated = generate_knowledge_cases()
    print(knowledge_stats(generated))
    print(generated[0]["description"])
    print(generated[-1]["description"])
