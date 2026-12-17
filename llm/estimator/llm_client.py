"""HTTP-клиент к LLM-сервису (контейнер llm_service) и получение от модели проверенного JSON."""

import base64
import json
import logging
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from llm.estimator.schemas import IncompleteJSON, Observations, parse_json_object

SchemaT = TypeVar("SchemaT", bound=BaseModel)
_usage: ContextVar[list | None] = ContextVar("estimate_token_counts", default=None)


def track_tokens(func):
    """Счётчики локального сервиса в пределах одной заявки, включая повторные ответы."""
    @wraps(func)
    def wrapped(*args, **kwargs):
        calls = []
        token = _usage.set(calls)
        trace = None
        try:
            result, trace = func(*args, **kwargs)
            return result, trace
        except Exception as error:
            trace = getattr(error, "trace", None)
            raise
        finally:
            _usage.reset(token)
            if calls:
                complete = all(c["input_tokens"] is not None and c["output_tokens"] is not None for c in calls)
                totals = {k: sum(c[k] for c in calls) if complete else None
                          for k in ("input_tokens", "output_tokens")}
                if isinstance(trace, dict):
                    trace["llm_usage"] = {**totals, "complete": complete, "calls": calls}
                logging.getLogger(__name__).info("LLM calls=%d input_tokens=%s output_tokens=%s",
                                                  len(calls), totals["input_tokens"], totals["output_tokens"])
    return wrapped


class LLMServiceError(RuntimeError):
    """LLM-сервис недоступен, ответил ошибкой или модель дважды нарушила схему ответа."""


class InputTooLong(ValueError):
    """Вход (фото + текст + кандидаты) длиннее лимита модели — нужно сократить список кандидатов."""


class LLMServiceClient:
    """Клиент LLM-сервиса поверх httpx."""

    def __init__(self, base_url: str, timeout_s: float = 900.0):
        """Создаёт HTTP-клиент.

        Принимает:
            base_url — адрес LLM-сервиса, например http://localhost:8002;
            timeout_s — таймаут одного запроса (генерация длинного JSON занимает минуты).
        Возвращает: ничего.
        """
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, trust_env=False)

    def close(self) -> None:
        self._http.close()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[bytes],
        max_new_tokens: int,
        schema: dict | None = None,
    ) -> str:
        """Отправляет промпт и фотографии модели и возвращает её текстовый ответ.

        Принимает:
            system_prompt — инструкции модели;
            user_prompt — данные заявки;
            images — фотографии (байты JPEG/PNG);
            max_new_tokens — максимальная длина ответа в токенах;
            schema — JSON-схема ответа; локальный сервис её не использует (схема уже в тексте промпта).
        Возвращает: текст ответа модели.
        Исключения: InputTooLong (HTTP 413), LLMServiceError (прочие ошибки).
        """
        payload = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            # Картинки передаются в JSON как base64-строки.
            "images": [base64.b64encode(image).decode("ascii") for image in images],
            "max_new_tokens": max_new_tokens,
        }
        try:
            response = self._http.post("/generate", json=payload)
        except httpx.HTTPError as error:
            raise LLMServiceError(
                f"LLM-сервис {self._http.base_url} недоступен: {error}. Запустите: docker compose up -d llm_service"
            ) from error
        if response.status_code == 413:
            raise InputTooLong(response.json().get("detail", "Вход слишком длинный"))
        if response.is_error:
            raise LLMServiceError(f"LLM-сервис ответил {response.status_code}: {response.text[:500]}")
        data = response.json()
        calls = _usage.get()
        if calls is not None:
            calls.append({
                "stage": schema.get("title", "json") if schema else "hyde",
                "images": len(images),
                "model": data.get("model"),
                **{k: data[k] if type(data.get(k)) is int and data[k] >= 0 else None
                   for k in ("input_tokens", "output_tokens")},
            })
        return data["text"]

    def ask_json(
        self,
        system_prompt: str,
        payload: dict,
        images: list[bytes],
        schema: type[SchemaT],
        validator: Callable[[SchemaT], None] | None = None,
        max_new_tokens: int = 1700,
    ) -> tuple[SchemaT, list[str]]:
        """Получает от модели ответ строго по схеме; при ошибке даёт модели одну повторную попытку.

        В промпт кладутся данные заявки и JSON-схема ответа. Ответ разбирается и проверяется
        Pydantic-схемой и (опционально) дополнительным валидатором. Если проверка не прошла,
        модель получает текст ошибки и отвечает заново; вторая ошибка — отказ, а не «тихое» принятие.

        Принимает:
            system_prompt — инструкции этапа;
            payload — данные заявки (будут переданы как JSON);
            images — фотографии;
            schema — Pydantic-класс ожидаемого ответа;
            validator — доп. проверка (например, номера фото в допустимых пределах);
            max_new_tokens — лимит длины ответа.
        Возвращает: кортеж (проверенный ответ, список сырых ответов модели — для трассировки).
        """
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        prompt = f"ДАННЫЕ ЗАЯВКИ:\n{body}\nJSON_SCHEMA:\n{schema_text}"
        attempts: list[str] = []
        for attempt in range(2):
            answer = self.generate(system_prompt, prompt, images, max_new_tokens, schema.model_json_schema())
            attempts.append(answer)
            try:
                value = schema.model_validate(parse_json_object(answer))
                if validator:
                    validator(value)
                return value, attempts
            except (ValueError, TypeError, ValidationError) as error:
                if attempt == 1:
                    failure = LLMServiceError(
                        f"Модель дважды вернула некорректный ответ. Ошибка проверки: {str(error)[:500]}"
                    )
                    # Сырые ответы обеих попыток — для трассировки (что именно модель ответила).
                    failure.attempts = attempts
                    raise failure from error
                # Повтор с теми же данными + описание ошибки: модель исправляет формат.
                unknown = ('При неизвестном количестве используй quantity=1, quantity_source="unknown".'
                           if schema is Observations else "При неизвестном количестве используй null.")
                if schema is Observations and isinstance(error, IncompleteJSON):
                    unknown += (" Верни компактный JSON без рассуждений. Сохрани все дефекты, числа и единицы. "
                                "Для каждого дефекта достаточно одного запроса в search_queries. "
                                "Заверши все массивы и объект.")
                prompt = (
                    f"ДАННЫЕ ЗАЯВКИ:\n{body}\nJSON_SCHEMA:\n{schema_text}\n"
                    f"Предыдущий ответ нарушил схему. Ошибка: {str(error)[:700]}. "
                    "Сформируй заново полный JSON без дополнительных полей. "
                    f"{unknown}"
                )
        raise AssertionError("недостижимо")  # цикл всегда завершается return или raise
