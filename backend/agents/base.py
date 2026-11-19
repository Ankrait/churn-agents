"""Базовые классы агентов и трассировщик Reasoning Log (иерархический)."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import get_settings
from backend.core.llm.manager import LLMError, LLMManager
from backend.core.models import ForecastState
from backend.db import repositories as repo
from backend.utils.async_utils import retry
from backend.utils.ids import new_id, utcnow
from backend.utils.logging import get_logger

logger = get_logger(__name__)


class AgentError(RuntimeError):
    pass


class ReasoningTracer:
    """Пишет шаги агентов в reasoning_logs с parent-child связями."""

    def __init__(self, session: AsyncSession, request_id: str):
        self.session = session
        self.request_id = request_id

    async def log(
        self,
        *,
        span_id: str,
        parent_id: Optional[str],
        agent_name: str,
        step: str,
        input_summary: str = "",
        output_summary: str = "",
        model_name: Optional[str] = None,
        parameters: Optional[dict[str, Any]] = None,
        status: str = "ok",
        tokens: int = 0,
        latency_ms: float = 0.0,
        started_at: Optional[Any] = None,
        finished_at: Optional[Any] = None,
    ) -> None:
        try:
            await repo.add_reasoning_log(
                self.session,
                request_id=self.request_id,
                span_id=span_id,
                parent_id=parent_id,
                agent_name=agent_name,
                step=step,
                input_summary=input_summary,
                output_summary=output_summary,
                model_name=model_name,
                parameters=parameters,
                status=status,
                tokens=tokens,
                latency_ms=latency_ms,
                started_at=started_at,
                finished_at=finished_at or utcnow(),
            )
        except Exception as exc:  # noqa: BLE001 — лог не должен ломать пайплайн
            logger.warning("reasoning_log_failed: %s", exc)


class BaseAgent(ABC):
    """Абстрактный агент: process(state) -> state + запись в reasoning_log."""

    name: str = "agent"

    def __init__(self, tracer: Optional[ReasoningTracer] = None, llm: Optional[LLMManager] = None):
        self.tracer = tracer
        self.llm = llm
        self._last_result: Any = None

    def get_last_result(self) -> Any:
        return self._last_result

    async def run(
        self,
        state: ForecastState,
        session: AsyncSession,
        parent_id: Optional[str] = None,
        input_summary: str = "",
    ) -> ForecastState:
        span_id = new_id("span")
        started_at = utcnow()
        started = time.perf_counter()
        status = "ok"
        try:
            state = await self.process(state, session, span_id)
            output = self.summary(state)
        except Exception as exc:
            status = "error"
            output = f"{type(exc).__name__}: {exc}"
            self._append_reasoning(state, span_id, parent_id, input_summary, output, status, started, started_at)
            if self.tracer:
                await self.tracer.log(
                    span_id=span_id,
                    parent_id=parent_id,
                    agent_name=self.name,
                    step=f"{self.name}.run",
                    input_summary=input_summary,
                    output_summary=output,
                    status=status,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    started_at=started_at,
                )
            raise
        tokens = 0
        if self.llm and self.llm.last_usage:
            tokens = self.llm.last_usage.prompt_tokens + self.llm.last_usage.completion_tokens
        self._append_reasoning(state, span_id, parent_id, input_summary, output, status, started, started_at, tokens)
        self._last_result = {"agent": self.name, "status": status, "summary": output}
        if self.tracer:
            await self.tracer.log(
                span_id=span_id,
                parent_id=parent_id,
                agent_name=self.name,
                step=f"{self.name}.run",
                input_summary=input_summary,
                output_summary=output,
                status=status,
                tokens=tokens,
                latency_ms=(time.perf_counter() - started) * 1000,
                started_at=started_at,
            )
        return state

    def _append_reasoning(
        self,
        state: ForecastState,
        span_id: str,
        parent_id: Optional[str],
        input_summary: str,
        output_summary: str,
        status: str,
        started: float,
        started_at: Any,
        tokens: int = 0,
    ) -> None:
        try:
            state.reasoning_log.append(
                {
                    "agent": self.name,
                    "step": f"{self.name}.run",
                    "span_id": span_id,
                    "parent_id": parent_id,
                    "input_summary": input_summary,
                    "output_summary": output_summary,
                    "status": status,
                    "tokens": tokens,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "started_at": started_at.isoformat() if hasattr(started_at, "isoformat") else str(started_at),
                }
            )
        except Exception:  # noqa: BLE001
            logger.debug("reasoning_log_append_failed", exc_info=True)

    @abstractmethod
    async def process(
        self, state: ForecastState, session: AsyncSession, span_id: str
    ) -> ForecastState:
        raise NotImplementedError

    def summary(self, state: ForecastState) -> str:
        return ""


class Agent(BaseAgent):
    """Агент, использующий LLM. Движок резолвится из AGENT_ENGINE."""

    temperature: float = 0.0
    max_new_tokens: int = 800
    hf_model_setting: str = "hf_model"
    ollama_model_setting: str = "ollama_model"

    def __init__(
        self,
        tracer: Optional[ReasoningTracer] = None,
        llm: Optional[LLMManager] = None,
        *,
        engine: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> None:
        super().__init__(tracer, llm)
        self.engine = self._resolve_engine(engine)
        if temperature is not None:
            self.temperature = temperature

    @staticmethod
    def _resolve_engine(engine: Optional[str]) -> str:
        settings = get_settings()
        requested = (engine or settings.agent_engine or "auto").lower()
        if requested == "auto":
            provider = settings.llm_provider.lower()
            if provider == "hf":
                return "huggingface"
            if provider == "ollama":
                return "ollama"
            return provider
        if requested == "huggingface" and not getattr(settings, "hf_model", ""):
            logger.warning("hf_model_not_set_fallback_to_ollama")
            return "ollama"
        return requested

    @retry(max_attempts=3, delay=1.0)
    async def _call_llm(
        self,
        prompt: str,
        *,
        system: str = "",
        metadata: Optional[dict[str, Any]] = None,
        request_id: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        if self.llm is None:
            raise LLMError("LLM-менеджер не сконфигурирован")
        settings = get_settings()
        return await self.llm.complete(
            system=system,
            prompt=prompt,
            metadata={**(metadata or {}), "seed": settings.llm_seed, "engine": self.engine},
            request_id=request_id,
            agent_name=self.name,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.max_new_tokens,
        )
