"""Масштаб работ по первичному описанию и проверенным группам других актов."""

import re
from collections import defaultdict
from decimal import Decimal
from statistics import median_low

from llm.estimator.quantities import mentions_count

_LAMPS = {"2-218", "2-219", "2-220", "2-228"}
_LIST = r"\d{1,3}(?:(?:\s*[,;]\s*|\s+и\s+)\d{1,3})+"
_PLACES = re.compile(
    rf"\b(?:этаж(?:и|ах)?|эт\.?|места|машино-места|парковочные места|помещения|подъезды)\s*[:№]?\s*(?P<after>{_LIST})(?!\d|\s*[-–]\s*\d)"
    rf"|(?<![\d.,-])(?P<before>{_LIST})\s*(?:эт(?:\.|аж(?:и|ах|а|ами)?)?|подъездах|помещениях|местах)(?!\w)",
    re.IGNORECASE,
)


def lamp_locations(source):
    """Число точек ремонта для оценки по истории. Само по себе не подтверждает число ламп."""
    if not re.search(r"\b(?:ламп\w*|освещен\w*|свет)\b", source, re.IGNORECASE):
        return None
    if mentions_count(source, "lamp") or re.search(
        r"\b(?:кроме|только|не менять|не замен|всего|из них|по\s+\d|частичн|одн[ау]|один|запас|либо|или\b|уже|щит|проводк|светильник\w* целиком|\d+\s*шт\b)",
        source,
        re.IGNORECASE,
    ):
        return None
    matches = list(_PLACES.finditer(source))
    if not matches:
        # Повторные отметки этажа с единицей у каждого числа. Не объединяем
        # списки разных подъездов и не извлекаем границы диапазона как адреса.
        floors = re.findall(
            r"(?<![\d-])(\d{1,2})\s*эт(?:аж(?:е)?\b|\.(?!\d)|\b)", source, re.IGNORECASE
        )
        if (
            len(floors) < 2
            or len(floors) > 30
            or len(set(map(int, floors))) != len(floors)
            or 0 in map(int, floors)
            or re.search(r"\d\s*[-–]\s*\d|между|с\s+\d+\s+по", source, re.IGNORECASE)
            or len(re.findall(r"подъезд|\b\d+п\b", source, re.IGNORECASE)) > 1
        ):
            return None
        return len(floors)
    points = set()
    entrances = set()
    for m in matches:
        if m["after"] and re.match(
            r"\s*(?:подъезд|п\.|кв\.|этаж|эт\.|шт|ламп)",
            source[m.end() :],
            re.IGNORECASE,
        ):
            return None
        # «Дом 10, 4 этаж» и «улица … 10, 4 эт.» — один этаж.
        if (
            m["before"]
            and re.fullmatch(r"\d+\s*,\s*\d+\s*эт(?:\.|аж)?", m[0], re.IGNORECASE)
            and not re.search(
                r"\b(?:на|\d{1,2}\s*(?:п|подъезд)\.?)\s+$",
                source[: m.start()],
                re.IGNORECASE,
            )
        ):
            return None
        if m["before"] and re.search(
            r"\b(?:дом|д\.|кв\.|корпус)\s*$", source[: m.start()], re.IGNORECASE
        ):
            return None
        if re.search(r"мест", m[0], re.IGNORECASE) and not re.search(
            r"паркинг|машино|парков", source, re.IGNORECASE
        ):
            return None
        entrance = None
        if len(matches) > 1:
            prefix = re.search(
                r"\b(\d{1,2})\s*(?:п|подъезд)\.?\s*$",
                source[: m.start()],
                re.IGNORECASE,
            )
            if not prefix or prefix[1] in entrances or "эт" not in m[0].lower():
                return None
            entrance = prefix[1]
            entrances.add(entrance)
        for token in re.findall(r"\d+", m["after"] or m["before"]):
            key = (entrance, int(token))
            if key in points or not key[1]:
                return None
            points.add(key)
    return len(points) if len(points) <= 30 else None


def scope_profiles(cases, descriptions, rates):
    """Один голос на группу. Тестируем оценку по числу мест с исключением целой группы."""
    samples = defaultdict(list)
    for (group, volumes, _), source in zip(cases, descriptions, strict=True):
        lighting = volumes.keys() & _LAMPS
        if len(lighting) != 1 or volumes.keys() & {
            "2-221",
            "2-245",
            "2-223",
            "2-224",
            "2-226",
            "2-227",
            "2-232",
        }:
            continue
        code = next(iter(lighting))
        qty = volumes[code]
        if rates[code].unit not in {"шт", "лампа"}:
            continue
        locations = lamp_locations(source)
        if locations and qty > 0 and qty == int(qty):
            samples[group].append((locations, int(qty)))
    if len(samples) < 10:
        return {"enabled": False, "groups": len(samples)}
    # Проверяем консервативную оценку по одной лампе на точку против минимума
    # и медианы аналогов. Каждый раз медиана строится без оцениваемой группы.
    typical = {g: median_low([q for _, q in rows]) for g, rows in samples.items()}
    losses = [0.0, 0.0, 0.0]
    for g, rows in samples.items():
        median = median_low([q for key, q in typical.items() if key != g])
        for locations, qty in rows:
            for j, prediction in enumerate((1, median, locations)):
                losses[j] += abs(prediction - qty) / len(rows)
    return {
        "groups": len(samples),
        "minimum_error": losses[0],
        "median_error": losses[1],
        "location_error": losses[2],
        "max_places": max(n for rows in samples.values() for n, _ in rows),
        "enabled": losses[2] < min(losses[:2]),
    }


def location_rule(source, line, profile):
    if (
        not profile.get("enabled")
        or line["work_id"] not in _LAMPS
        or line["unit"] not in {"шт", "лампа"}
    ):
        return None
    places = lamp_locations(source)
    if not places or places > profile["max_places"]:
        return None
    return {
        "quantity": str(places),
        "groups": profile["groups"],
        "scope": "locations",
        "evidence": f"Плановая оценка по одной лампе на каждое из {places} перечисленных мест. "
        f"Правило проверено на {profile['groups']} группах истории.",
    }


def check_low_cost(result, trace, history):
    """Сравниваем только стоимость одной работы в текущих тарифах. Суммы не исправляем."""
    for w in result.get("works", []):
        if (
            w["work_id"] == "2-197"
            and w.get("minimum_applied")
            and "фильтрующих элементов" in w["name"].lower()
        ):
            trace["missing_filter_capacity"] = True
            result["warnings"].append(
                "Указан минимальный объём замены картриджей. Для групповой замены проверьте "
                "число фильтров и картриджей на фильтр по паспорту оборудования."
            )
    if history is None or len(result.get("works", [])) != 1:
        return
    line = result["works"][0]
    if (
        not line.get("minimum_applied")
        or not line.get("unit_price_rub")
        or not line.get("amount_rub")
    ):
        return
    rule = history.cost_checks.get(line["work_id"]) or history.volumes.get(
        (line["work_id"], "all")
    )
    if (
        not rule
        or rule["groups"] < 10
        or rule["name"] != line["name"]
        or rule["unit"] != line["unit"]
    ):
        return
    reference = Decimal(rule["median"]) * Decimal(line["unit_price_rub"])
    if reference <= 0 or Decimal(line["amount_rub"]) * 2 > reference:
        return
    trace["low_work_cost"] = {
        "code": line["work_id"],
        "groups": rule["groups"],
        "median_quantity": rule["median"],
        "reference_rub": str(reference),
    }
    result["warnings"].append(
        f"ПЗР {line['work_id']}. Стоимость работы по минимальному объёму не превышает половины "
        f"оценки по медиане {rule['median']} {line['unit']} для {rule['groups']} групп истории. "
        "Проверьте объём. Сумма не увеличена."
    )
