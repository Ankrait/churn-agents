"""Иерархия доменных исключений и её сериализация для FastAPI."""
from __future__ import annotations

from typing import Any, Optional


class MFLException(RuntimeError):
    """Базовое исключение проекта с кодом и HTTP-статусом."""

    code = "internal_error"
    status_code = 500

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        status_code: Optional[int] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code
        self.context = context or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.code,
            "message": self.message,
            "status_code": self.status_code,
        }
        if self.context:
            payload["context"] = self.context
        return payload


class ConfigurationError(MFLException):
    code = "configuration_error"
    status_code = 500


class UnknownEvalModeError(MFLException):
    code = "unknown_eval_mode"
    status_code = 400


class EngineError(MFLException):
    code = "engine_error"
    status_code = 502


class EngineUnavailableError(EngineError):
    code = "engine_unavailable"
    status_code = 503


class EngineFallbackTriggeredError(EngineError):
    code = "engine_fallback_triggered"
    status_code = 503


class ModelNotLoadedError(MFLException):
    code = "model_not_loaded"
    status_code = 503


class DatasetError(MFLException):
    code = "dataset_error"
    status_code = 422


class TrainingError(MFLException):
    code = "training_error"
    status_code = 500


class RetrievalError(MFLException):
    code = "retrieval_error"
    status_code = 502


class KnowledgeBaseError(MFLException):
    code = "knowledge_base_error"
    status_code = 500


class HITLERror(MFLException):
    code = "hitl_error"
    status_code = 400


class UncertainExampleNotFoundError(HITLERror):
    code = "uncertain_example_not_found"
    status_code = 404


class PredictionNotFoundError(MFLException):
    code = "prediction_not_found"
    status_code = 404


class WorkerError(MFLException):
    code = "worker_error"
    status_code = 500


class AuthenticationError(MFLException):
    code = "authentication_error"
    status_code = 401


class AuthorizationError(MFLException):
    code = "authorization_error"
    status_code = 403
