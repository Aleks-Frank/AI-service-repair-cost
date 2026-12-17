"""Схемы структурированных ответов LLM и разбор JSON из текста модели.

Модель обязана отвечать JSON строго по этим схемам. Pydantic проверяет ответ:
лишние поля, неверные типы, слишком длинные списки — ошибка, и модель отвечает повторно.
Так «фантазии» модели отсекаются до того, как попадут в смету.
"""

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Базовая схема: запрещает поля, которых нет в описании (extra='forbid')."""

    model_config = ConfigDict(extra="forbid")


# --- Этап 1: что видно на фотографиях -------------------------------------------------


class Finding(StrictModel):
    """Один дефект или участок ремонта, найденный на фото."""

    finding_id: str = Field(min_length=1, max_length=30)
    # Объект («розетка», «стена в подъезде») и что с ним не так.
    object_name: str = Field(min_length=1, max_length=200)
    visible_issue: str = Field(min_length=1, max_length=700)
    # На каких фото виден дефект (нумерация с 1); пустой список — заявка без фото.
    image_numbers: list[int] = Field(max_length=4)
    # Короткие запросы «объект + работа» для поиска в справочнике («смена розетки»).
    search_queries: list[str] = Field(min_length=1, max_length=3)
    # --- Структура ремонта (необязательные поля: старые трассировки без них читаются). ---
    # Что нужно сделать («замена лампы», «замена светильника целиком», «ремонт короба»).
    operation: str = Field(default="", max_length=200)
    # confirmed — операция прямо названа в заявке или осмотре; inferred — выведена, но вариант
    # один и очевиден; unknown — возможны разные операции (лампа или светильник целиком, проводка…).
    operation_status: Literal["confirmed", "inferred", "unknown"] = "inferred"
    # При unknown — возможные варианты операции (ни один не считается установленным).
    possible_operations: list[str] = Field(default_factory=list, max_length=4)
    # Где объект: в помещении, снаружи или неизвестно.
    environment: Literal["indoor", "outdoor", "unknown"] = "unknown"
    # Что уточнить при осмотре (тип изделия, количество, высота и способ доступа…).
    questions: list[str] = Field(default_factory=list, max_length=4)
    # --- Количество объектов (для описания дефекта). ---
    # Количество однотипных объектов, требующих одной операции (4 светильника, 3 розетки, 5 плиток).
    quantity: int = Field(default=1, ge=1, le=100)
    # Источник: photo_count (посчитаны на фото), description (указано в тексте заявки),
    # inspection (из комментария мастера), inferred (косвенно выведено), unknown (неизвестно, принято 1).
    quantity_source: Literal["photo_count", "description", "inspection", "inferred", "unknown"] = "unknown"
    # Откуда взято число: цитата из текста ИЛИ описание с фото ("Видно 4 светильника на фото 1, 2").
    quantity_evidence: str = Field(default="", max_length=300)

    @model_validator(mode="before")
    @classmethod
    def normalize_observation_fields(cls, data: object) -> object:
        """Приводит служебный ID и неуказанное количество к формату наблюдения."""
        if not isinstance(data, dict):
            return data
        key = data.get("finding_id")
        if isinstance(key, str) and len(key) > 30:
            # ID создаётся здесь впервые. Одинаковые ID остаются одинаковыми для unique_findings.
            data = {**data, "finding_id": "f_" + hashlib.sha256(key.encode()).hexdigest()[:16]}
        if "quantity" in data and data["quantity"] is None:
            data = {**data, "quantity": 1, "quantity_source": "unknown", "quantity_evidence": ""}
        return data


class Observations(StrictModel):
    """Результат анализа фотографий."""

    summary: str = Field(max_length=1500)
    # Показывают ли фото один участок «до и после» — только при явном указании в описании.
    image_relation: Literal["before_only", "before_after", "unknown"]
    findings: list[Finding] = Field(max_length=5)
    # Чего не видно по фото: размеры, материал, диаметр и т.п.
    unknowns: list[str] = Field(max_length=10)

    @model_validator(mode="after")
    def unique_findings(self) -> "Observations":
        """Проверяет, что идентификаторы дефектов не повторяются.

        Принимает: ничего (проверяет уже заполненную схему).
        Возвращает: эту же схему, если всё в порядке.
        """
        ids = [finding.finding_id for finding in self.findings]
        if len(ids) != len(set(ids)):
            raise ValueError("finding_id должны быть уникальны; один дефект не дублируется по фото.")
        return self


# --- Этап 2: какие работы выбрать из кандидатов --------------------------------------


class MaterialNeed(StrictModel):
    """Материал, нужный для выполнения работы: что искать в прайсах и сколько на единицу работы."""

    # Описание для поиска в прайсах: тип товара и известные характеристики, без артикулов и цен
    # («розетка с заземлением скрытой установки белая», «лампа светодиодная E27»).
    query: str = Field(min_length=3, max_length=200)
    # Сколько материала на одну единицу работы (на 1 шт смены розетки — 1 розетка).
    qty_per_work_unit: float = Field(gt=0, le=1000, allow_inf_nan=False)
    # Единица: изделия — штуки или метры; расходники — кг или л (расход вещества), а если
    # оценить расход нельзя — «шт» (упаковки). Упаковку нужного размера подбирает программа.
    unit: Literal["шт", "м", "кг", "л"]
    # Расходник (смесь, грунтовка, очиститель): норм расхода нет, количество оценено моделью.
    consumable: bool = False
    reason: str = Field(default="", max_length=300)

    @model_validator(mode="before")
    @classmethod
    def consumable_units(cls, data: object) -> object:
        """Приводит единицу расходника к допустимой: кг, л или упаковки («шт»).

        Модель иногда пишет единицу работы («м», «м2», «м3») — такой материал считается расходником
        в упаковках, иначе весь ответ этапа 2 был бы отклонён из-за одной единицы.
        «г» и «мл» переводятся в кг и л.

        Принимает: data — сырой словарь ответа модели.
        Возвращает: словарь с исправленными unit, qty_per_work_unit и consumable.
        """
        if not isinstance(data, dict):
            return data
        unit = str(data.get("unit") or "").strip().lower().rstrip(".")
        small = {"г": "кг", "мл": "л"}
        if unit in small and isinstance(data.get("qty_per_work_unit"), (int, float)):
            data = {**data, "unit": small[unit], "qty_per_work_unit": data["qty_per_work_unit"] / 1000}
            unit = small[unit]
        if unit in ("кг", "л"):
            return {**data, "unit": unit, "consumable": True}
        if data.get("consumable") or unit not in ("шт", "м"):
            return {**data, "consumable": True, "unit": "шт"}
        return data


class WorkChoice(StrictModel):
    """Выбранная работа: код расценки из кандидатов, обоснование и объём (если его можно установить)."""

    finding_id: str = Field(min_length=1, max_length=30)
    # Код расценки из справочника (например, «2-236»). Должен быть среди кандидатов.
    work_id: str = Field(min_length=1, max_length=30)
    reason: str = Field(min_length=1, max_length=800)
    # Общий объём этой работы по дефекту.
    quantity: float | None = Field(default=None, gt=0, le=1_000_000, allow_inf_nan=False)
    quantity_unit: str = Field(default="", max_length=40)
    # Откуда объём: из описания (нужна цитата), подсчёт предметов на фото или неизвестен.
    # description — число из текста заявки; visible_count — счёт предметов на фото;
    # estimate — оценка модели по фото и описанию (в заявках чисел обычно нет); unknown — оценить нельзя.
    # inspection — число из записи осмотра мастера (нужна цитата из неё).
    quantity_source: Literal["inspection", "description", "visible_count", "estimate", "unknown"] = "unknown"
    quantity_evidence: str = Field(default="", max_length=500)
    image_numbers: list[int] = Field(default_factory=list, max_length=4)
    # Совместимость позиции с дефектом по осям (самооценка модели; «no» по любой оси — позиция
    # отклоняется кодом). Значения по умолчанию — для старых ответов без этих полей.
    object_match: Literal["yes", "no", "unclear"] = "unclear"
    operation_match: Literal["yes", "no", "unclear"] = "unclear"
    scale_match: Literal["yes", "no", "unclear"] = "unclear"
    environment_match: Literal["yes", "no", "unclear"] = "unclear"
    # Основные материалы для работы (норм расхода нет — их предлагает модель).
    materials: list[MaterialNeed] = Field(default_factory=list, max_length=5)


class Selection(StrictModel):
    """Выбор работ: основной вариант, альтернативы, работы без расценки и допущения."""

    works: list[WorkChoice] = Field(max_length=15)
    alternatives: list[WorkChoice] = Field(max_length=10)
    unmatched_works: list[str] = Field(max_length=8)
    assumptions: list[str] = Field(max_length=10)

    @model_validator(mode="before")
    @classmethod
    def reject_partial_alternatives(cls, data: object) -> object:
        # Сохраняем основной выбор. Частичное совпадение в альтернативе
        # отклоняем той же проверкой, что и no. Исходный ответ остаётся в trace.
        if not isinstance(data, dict) or not data.get("works") or not isinstance(data.get("alternatives"), list):
            return data
        axes = {"object_match", "operation_match", "scale_match", "environment_match"}
        alternatives = [
            {k: "no" if k in axes and v == "partial" else v for k, v in alt.items()}
            if isinstance(alt, dict) else alt for alt in data["alternatives"]
        ]
        return {**data, "alternatives": alternatives}


# --- Этап 3: какой именно товар взять для каждой потребности ----------------------------


class MaterialChoice(StrictModel):
    """Подходящие товары для одной потребности: артикулы из кандидатов или пустой список."""

    need_id: str = Field(min_length=1, max_length=20)
    # ВСЕ подходящие по типу и характеристикам кандидаты (в том числе разные фасовки);
    # самый выгодный по цене и объёму выберет программа. Пустой список — подходящих нет.
    articles: list[str] = Field(default_factory=list, max_length=10)
    reason: str = Field(default="", max_length=300)

    @field_validator("reason", mode="before")
    @classmethod
    def shorten_comment(cls, value: object) -> object:
        # Ограничиваем только пояснение. Полный текст остаётся в raw_material_selection.
        if isinstance(value, str) and len(value) > 300:
            return value[:299] + "…"
        return value


class DefectMaterials(StrictModel):
    """Материалы для устранения дефекта, у которого работа не определена («Ремонтные работы»)."""

    materials: list[MaterialNeed] = Field(default_factory=list, max_length=4)
    reason: str = Field(default="", max_length=200)  # Почему именно эти материалы или почему пусто


class MaterialSelection(StrictModel):
    """Выбор товаров для всех потребностей сметы."""

    choices: list[MaterialChoice] = Field(max_length=40)


class IncompleteJSON(ValueError):
    """В ответе нет целого объекта JSON."""


def parse_json_object(text: str) -> dict:
    """Достаёт JSON-объект из ответа модели (текст никогда не исполняется).

    Модель иногда добавляет пояснение перед JSON или блок рассуждений <think>…</think>.
    Сначала пробуем разобрать весь текст, затем — с первой открывающей фигурной скобки.

    Принимает: text — ответ модели.
    Возвращает: словарь из JSON.
    Исключения: ValueError, если полного JSON-объекта в тексте нет.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    # У Thinking-моделей открывающий <think> стоит в самом промпте, и в ответе остаётся
    # только «рассуждение…</think>JSON». Берём всё, что после последнего </think>.
    text = text.rsplit("</think>", 1)[-1].strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start >= 0:
        try:
            # raw_decode разбирает JSON с начала строки и игнорирует «хвост» после него.
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    raise IncompleteJSON("Модель не вернула полный JSON-объект.")
