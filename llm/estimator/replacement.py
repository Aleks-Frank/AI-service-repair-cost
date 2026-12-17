"""Приоритет комплексной расценки при замене. Правила привязаны к названиям ПЗР."""

import re
from dataclasses import dataclass

from llm.estimator.compatibility import action_of, work_conflicts, work_object
from llm.estimator.quantities import work_product
from rag.db import Rate
from rag.term_dictionary import stems


@dataclass
class Replacement:
    rates: list[Rate]
    mode: str  # direct, pair, review


def replacement_kind(finding, source: str) -> str | None:
    """Распознаём предмет именно операции, чтобы не принять смену лампы за смену светильника."""
    text = source if action_of(source) else finding.operation
    if action_of(text) != "replacement" or re.search(
        r"\b(?:не\s+(?:замен|меня)|без\s+замен|замен\w+\s+не\b|или\b)", text, re.IGNORECASE
    ):
        return None
    kind = work_product(text)
    if not kind and not work_object(text) and action_of(finding.operation) == "replacement":
        kind = work_product(finding.operation)
    if kind == "valve" and not re.search(
        r"\b(?:муфтов|фланцев|запорн|арматур|вентил[ьяеи]|шаров|задвиж)", text, re.IGNORECASE
    ):
        return None
    if kind == "valve" and re.search(r"\b(?:бачк|бачок|пожарн|газов|радиатор)", text, re.IGNORECASE):
        return None
    if kind in {"socket", "switch"} and not re.search(
        r"автомат|пакетн|силов|телефон|интернет|компьютер|телевиз|слаботоч", text, re.IGNORECASE
    ):
        return kind
    if kind in {"sink", "toilet", "bath", "fixture", "valve"}:
        return kind
    return "exact" if not kind and work_object(text) else None


def _connection(text: str) -> str | None:
    kinds = set(re.findall(r"\b(?:муфтов|фланцев)", text.lower()))
    if re.search(r"\b[вн]р\s*/\s*[вн]р\b", text, re.IGNORECASE):
        kinds.add("муфтов")
    return next(iter(kinds)) if len(kinds) == 1 else None


def nominal_diameter(text: str, *, marked_only: bool = False) -> int | None:
    """В прайсе доверяем только Ду/DN. Указанная отдельно длина тоже может быть в мм."""
    values = {int(v) for v in re.findall(r"\b(?:ду|dn)\s*[-:=]?\s*([1-9]\d{0,2})(?=\b|мм\b)", text, re.IGNORECASE)}
    if not values and not marked_only:
        values = {
            int(v)
            for v in re.findall(r"(?:\bдиаметр\w*|[ø⌀])\s*[-:=]?\s*([1-9]\d{0,2})(?=\b|мм\b)", text, re.IGNORECASE)
        }
    return next(iter(values)) if len(values) == 1 else None


def _fits(name: str, diameter: int) -> bool:
    low = re.search(r"свыше\s+(\d+)", name, re.IGNORECASE)
    high = re.search(r"\bдо\s+(\d+)\s*мм", name, re.IGNORECASE)
    return bool((low or high) and (not low or diameter > int(low[1])) and (not high or diameter <= int(high[1])))


def valve_review_pairs(text: str, rates):
    """Возможные пары до осмотра. Границы берутся из наименований ПЗР, а не из предположения о Ду."""
    connection, diameter = _connection(text), nominal_diameter(text)
    if "электропривод" in text or "электрическим приводом" in text:
        return
    groups = {}
    for rate in rates:
        name = rate.name.lower()
        if not re.match(r"^(?:демонтаж|установка) (?:фланцевой|муфтовой) арматуры", name):
            continue
        if "электрическим приводом" in name or (connection and _connection(name) != connection):
            continue
        low = re.search(r"свыше\s+(\d+)", name)
        high = re.search(r"\bдо\s+(\d+)\s*мм", name)
        if not (low or high) or (diameter and not _fits(name, diameter)):
            continue
        key = (_connection(name), low and low[1], high and high[1], rate.unit)
        groups.setdefault(key, []).append(rate)
    for pair in groups.values():
        if len(pair) == 2 and pair[0].unit == "шт" and {action_of(r.name) for r in pair} == {"removal", "installation"}:
            yield sorted(pair, key=lambda r: action_of(r.name) != "removal")


def replacement_options(kind: str, finding, source: str, catalog: list[Rate]) -> Replacement | None:
    """В выбор идут только варианты для того же изделия. Пара требует подтверждённых условий."""
    text = source or finding.operation
    if kind == "fixture" and (
        finding.environment == "outdoor"
        or re.search(r"наружн|уличн|на опор|на столб|подвесн\w* потол|армстронг|грильято", text, re.IGNORECASE)
    ):
        # В ПЗР для этих способов доступа есть отдельные работы со своим составом.
        return None
    if kind == "exact":
        # У остальных изделий требуем совпадения всей именной группы без дополнительных
        # условий в названии. Например, «смена сифона» при запросе «заменить сифон».
        operation = source if action_of(source) == "replacement" else finding.operation
        obj = stems(work_object(operation))
        same = [
            r
            for r in catalog
            if obj
            and r.unit == "шт"
            and r.code != "1-282"
            and re.match(r"^(?:смена|замена)\s+", r.name, re.IGNORECASE)
            and stems(r.name.split(maxsplit=1)[1]) == obj
            and not re.search(r"\d", r.name)
        ]
    else:
        same = [
            r
            for r in catalog
            if r.code != "1-282"
            and r.unit == "шт"
            and work_product(r.name, text) == kind
            and not work_conflicts(finding.operation, finding.environment, r.name)
        ]
    direct = [r for r in same if action_of(r.name) == "replacement"]
    if kind in {"switch", "socket"}:
        direct = [r for r in direct if "выключателей и розеток" in r.name.lower()]
    if kind == "valve":
        # Водоразборный кран и трубопроводная арматура — разные изделия.
        direct = [r for r in direct if re.search(r"арматур|вентил[ьяеи]|шаров|задвиж", r.name, re.IGNORECASE)]
        connection, diameter = _connection(source), nominal_diameter(source)
        direct = [
            r
            for r in direct
            if (not _connection(r.name) or _connection(r.name) == connection)
            and (not nominal_diameter(r.name) or nominal_diameter(r.name) == diameter)
            and ("мм" not in r.name or (diameter and _fits(r.name, diameter)))
        ]
    if kind == "fixture":
        if re.search(r"люминесцент", text, re.IGNORECASE):
            direct = [r for r in direct if "люминесцент" in r.name.lower()]
        elif re.search(r"светодиод|\bled\b|накаливания", text, re.IGNORECASE):
            direct = [r for r in direct if "люминесцент" not in r.name.lower()]
    if direct:
        priced = [r for r in direct if r.unit_price and r.unit_price > 0]
        return Replacement(priced or direct, "direct" if priced else "review")
    if kind != "valve":
        return None
    parts = [
        r
        for r in same
        if action_of(r.name) in ("removal", "installation")
        and _connection(r.name)
        and "электрическим приводом" not in r.name.lower()
    ]
    suitable = [
        r
        for r in parts
        if (not connection or _connection(r.name) == connection) and (not diameter or _fits(r.name, diameter))
    ]
    if (
        connection
        and diameter
        and len(suitable) == 2
        and not re.search(r"электропривод|электрическим приводом", text, re.IGNORECASE)
        and {action_of(r.name) for r in suitable} == {"removal", "installation"}
        and all(r.unit_price and r.unit_price > 0 for r in suitable)
    ):
        return Replacement(sorted(suitable, key=lambda r: action_of(r.name) != "removal"), "pair")
    return Replacement(suitable or parts, "review")
