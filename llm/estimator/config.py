"""Настройки конвейера составления сметы (читаются из .env, как и настройки RAG-модуля)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from llm.estimator.equipment_catalog import AERIAL_PLATFORM
from llm.estimator.llm_client import LLMServiceClient


class EstimatorSettings(BaseSettings):
    """Параметры обращения к LLM и подготовки фотографий."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_service_url: str = "http://localhost:8002"
    # Генерация длинного JSON 4-битной моделью занимает до нескольких минут.
    llm_timeout_s: float = 900.0
    # Фото уменьшаются до этого числа пикселей перед отправкой: меньше токенов и видеопамяти.
    max_image_pixels: int = 524_288
    max_images: int = 4
    # Сколько кандидатов RAG оставлять на один дефект (при слишком длинном входе уменьшается).
    candidates_per_finding: int = 6
    # Поиск работ и по исходному тексту заявки (ветка description и общий запрос переранжирования
    # в find_candidates). Включён по EXP-C1: текст жильца находит работы лучше запросов модели (5 против 3 из 11).
    search_by_description: bool = True
    # Решение владельца (эксперимент B6): в местах общего пользования при неизвестном типе лампы
    # вместо 2-218/2-219 (цоколь E27) ставится 2-220 (T8/G13). См. llm/estimator/lamp_defaults.py.
    default_linear_lamps_common_areas: bool = False
    # Тариф автовышки — решение владельца (06.11.2026): 9 000 руб. за 1 шт (выезд), как в итоговых
    # калькуляциях АВР. В ПЗР и прайсах позиции нет. Пустое значение в .env отключает расчёт техники.
    aerial_platform_tariff_rub: float | None = AERIAL_PLATFORM["tariff_rub"]
    aerial_platform_tariff_unit: str = AERIAL_PLATFORM["unit"]
    # Лимиты длины ответа модели (в токенах) для двух этапов. Для Thinking-моделей их нужно
    # увеличить: рассуждение перед JSON занимает тысячи токенов.
    observation_max_tokens: int = 1500
    # Этап 2 возвращает и работы, и материалы к ним — ответ длиннее, чем раньше.
    selection_max_tokens: int = 3000
    # Этап 3: выбор товаров из прайсов — сколько кандидатов на потребность и лимит ответа.
    material_candidates: int = 5
    material_selection_max_tokens: int = 1500
    # Какая модель отвечает: local — свой llm_service (Qwen3-VL); openai — облачная модель через
    # OpenAI-совместимый API (OpenRouter, vLLM; см. llm/estimator/openai_client.py);
    # opencode — бесплатные модели opencode Zen через CLI; anthropic — модели Claude.
    llm_provider: str = "local"
    openai_base_url: str = "https://opencode.ai/inference/openai/v1"
    openai_model: str = ""
    openai_api_key: str = ""
    # Лимит ответа облачной модели: у рассуждающих моделей рассуждение входит в лимит.
    openai_max_tokens: int = 16000
    # opencode — бесплатные модели opencode Zen через CLI (см. llm/estimator/opencode_client.py).
    opencode_model: str = ""
    opencode_binary: str = "~/.opencode/bin/opencode"
    # anthropic — модели Claude (см. llm/estimator/anthropic_client.py); ключ ANTHROPIC_API_KEY в .env.
    anthropic_model: str = ""
    anthropic_api_key: str = ""
    anthropic_effort: str = ""  # low / medium / high; пусто — по умолчанию модели
    anthropic_base_url: str = ""  # адрес посредника, совместимого с Anthropic API (пусто — напрямую)


def build_llm_client(settings: EstimatorSettings) -> LLMServiceClient:
    """Создаёт клиента модели по настройке llm_provider.

    Принимает: settings — настройки конвейера.
    Возвращает: LLMServiceClient (локальный llm_service), OpenAICompatClient, OpencodeClient или AnthropicClient (облачные).
    Исключения: ValueError — неизвестный провайдер или не задана облачная модель.
    """
    if settings.llm_provider == "openai":
        if not settings.openai_model:
            raise ValueError("LLM_PROVIDER=openai: задайте OPENAI_MODEL в .env")
        from llm.estimator.openai_client import OpenAICompatClient

        return OpenAICompatClient(settings.openai_base_url, settings.openai_model, settings.openai_api_key,
                                  settings.llm_timeout_s, settings.openai_max_tokens)
    if settings.llm_provider == "opencode":
        if not settings.opencode_model:
            raise ValueError("LLM_PROVIDER=opencode: задайте OPENCODE_MODEL в .env")
        from llm.estimator.opencode_client import OpencodeClient

        return OpencodeClient(settings.opencode_model, settings.opencode_binary, settings.llm_timeout_s)
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_model:
            raise ValueError("LLM_PROVIDER=anthropic: задайте ANTHROPIC_MODEL в .env")
        from llm.estimator.anthropic_client import AnthropicClient

        return AnthropicClient(settings.anthropic_model, settings.anthropic_api_key, settings.anthropic_effort,
                               settings.llm_timeout_s, base_url=settings.anthropic_base_url)
    if settings.llm_provider != "local":
        raise ValueError(f"Неизвестный LLM_PROVIDER={settings.llm_provider!r}: "
                         "допустимо local, openai, opencode или anthropic.")
    return LLMServiceClient(settings.llm_service_url, settings.llm_timeout_s)


@lru_cache
def get_estimator_settings() -> EstimatorSettings:
    """Возвращает единственный экземпляр настроек.

    Принимает: ничего.
    Возвращает: EstimatorSettings.
    """
    return EstimatorSettings()
