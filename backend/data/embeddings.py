"""Эмбеддинги: PCA-отпечатки датасетов и текстовые эмбеддинги кейсов."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from backend.core.config import get_settings
from backend.utils.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")


class HashingEmbedder:
    """Детерминированный offline-эмбеддер: хэширование слов и 3-грамм.

    Не требует загрузки моделей и работает одинаково в любом процессе.
    Используется как fallback, если sentence-transformers недоступен.
    """

    backend = "hashing"

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def _bucket(token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % 1_000_003, 1.0 if (value >> 20) & 1 else -1.0

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower())
            features: list[str] = []
            for token in tokens:
                features.append(token)
                if len(token) >= 4:
                    features.extend(token[i : i + 3] for i in range(len(token) - 2))
            for feature in features:
                index, sign = self._bucket(feature)
                matrix[row, index % self.dim] += sign
        if normalize:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms
        return matrix


class EmbeddingModel:
    """Singleton текстовых эмбеддингов (sentence-transformers или hashing fallback)."""

    _instance: Optional["EmbeddingModel"] = None
    _model: object | None = None
    _backend: str = ""
    _dimension: int = 0

    def __new__(cls) -> "EmbeddingModel":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None
        cls._model = None
        cls._backend = ""
        cls._dimension = 0

    @classmethod
    def _load(cls) -> None:
        if cls._model is not None:
            return
        settings = get_settings()
        requested = (settings.embedding_backend or "auto").lower()
        if requested in {"auto", "sentence-transformers"}:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                cls._model = SentenceTransformer(settings.embedding_model)
                cls._backend = "sentence-transformers"
                cls._dimension = int(cls._model.get_sentence_embedding_dimension())
                logger.info(
                    "embedding_model_loaded",
                    extra={"extra_fields": {"backend": cls._backend, "dim": cls._dimension}},
                )
                return
            except Exception as exc:  # noqa: BLE001
                if requested == "sentence-transformers":
                    raise RuntimeError(f"Не удалось загрузить sentence-transformers: {exc}") from exc
                logger.info("sentence_transformers_unavailable_use_hashing: %s", exc)
        cls._model = HashingEmbedder(dim=settings.embedding_dim)
        cls._backend = "hashing"
        cls._dimension = settings.embedding_dim

    @property
    def dimension(self) -> int:
        self._load()
        return self._dimension

    @property
    def backend(self) -> str:
        self._load()
        return self._backend

    def encode(self, texts: Iterable[str], normalize: bool = True) -> np.ndarray:
        self._load()
        values = [str(text) for text in texts]
        if not values:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._backend == "sentence-transformers":
            vectors = np.asarray(
                self._model.encode(values, normalize_embeddings=normalize, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            vectors = self._model.encode(values, normalize=normalize)  # type: ignore[attr-defined]
        if vectors.shape[1] != self.dimension:
            if vectors.shape[1] < self.dimension:
                vectors = np.pad(vectors, ((0, 0), (0, self.dimension - vectors.shape[1])))
            else:
                vectors = vectors[:, : self.dimension]
        return np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)


def fingerprint_matrix(fingerprints: Iterable[dict[str, float]], keys: Optional[list[str]] = None) -> np.ndarray:
    rows = list(fingerprints)
    if not rows:
        return np.zeros((0, 0), dtype=float)
    if keys is None:
        keys = sorted(rows[0].keys())
    matrix = np.array([[float(row.get(key, 0.0)) for key in keys] for row in rows], dtype=float)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


class DatasetEmbedder:
    """Снижение размерности до `dim` (по умолчанию 128) через PCA."""

    def __init__(self, dim: int = 128, random_state: int = 42):
        self.dim = dim
        self.random_state = random_state
        self.keys: list[str] = []
        self.scaler: Optional[StandardScaler] = None
        self.pca: Optional[PCA] = None
        self.effective_dim = 0

    def fit(self, fingerprints: list[dict[str, float]]) -> "DatasetEmbedder":
        matrix = fingerprint_matrix(fingerprints)
        if matrix.size == 0:
            raise ValueError("Невозможно обучить эмбеддер на пустом наборе")
        self.keys = sorted(fingerprints[0].keys())
        matrix = fingerprint_matrix(fingerprints, self.keys)
        self.scaler = StandardScaler().fit(matrix)
        scaled = self.scaler.transform(matrix)
        n_components = int(min(self.dim, scaled.shape[0], scaled.shape[1]))
        if n_components >= 2:
            self.pca = PCA(n_components=n_components, random_state=self.random_state).fit(scaled)
            self.effective_dim = n_components
        else:
            self.pca = None
            self.effective_dim = scaled.shape[1]
        logger.info(
            "embedder_fitted",
            extra={
                "extra_fields": {
                    "samples": matrix.shape[0],
                    "raw_dim": matrix.shape[1],
                    "effective_dim": self.effective_dim,
                }
            },
        )
        return self

    def transform(self, fingerprints: list[dict[str, float]]) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("Эмбеддер не обучен")
        matrix = fingerprint_matrix(fingerprints, self.keys)
        scaled = self.scaler.transform(matrix)
        vectors = self.pca.transform(scaled) if self.pca is not None else scaled
        if vectors.shape[1] < self.dim:
            padding = np.zeros((vectors.shape[0], self.dim - vectors.shape[1]), dtype=float)
            vectors = np.hstack([vectors, padding])
        elif vectors.shape[1] > self.dim:
            vectors = vectors[:, : self.dim]
        return np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_one(self, fingerprint: dict[str, float]) -> np.ndarray:
        return self.transform([fingerprint])[0]

    def save(self, path: Optional[Path] = None) -> Path:
        if path is None:
            path = get_settings().artifacts_path / "embedder.joblib"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DatasetEmbedder":
        if path is None:
            path = get_settings().artifacts_path / "embedder.joblib"
        return joblib.load(Path(path))

    @classmethod
    def exists(cls, path: Optional[Path] = None) -> bool:
        if path is None:
            path = get_settings().artifacts_path / "embedder.joblib"
        return Path(path).exists()
