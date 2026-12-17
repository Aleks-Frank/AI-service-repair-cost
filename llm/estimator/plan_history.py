"""Статистика объёма по независимым группам истории. Только план, без переноса расценок."""

import re
from collections import defaultdict
from decimal import Decimal
from statistics import median_low


def scale(text):
    text = text.lower().replace("ё", "е")
    # Множественное число помогает выбрать группу аналогов. Этажи и опоры не считаем изделиями.
    if re.search(
        r"\b(?:ламп(?:ы|очек|очки|ам|ами)?|светильник(?:и|ов|ам|ами)|холлах|этажах|подъездах|"
        r"доводчик(?:и|ов|ах)|плафон(?:ы|ов|ах)|стояк(?:ов|и|ах)|дверей|дверях|радиатор(?:ы|ов|ах)|комнатах|батареях)\b",
        text,
    ):
        return "multiple"
    return "ordinary"


def volume_profiles(cases, descriptions, rates):
    buckets = defaultdict(lambda: defaultdict(list))
    for (group, volumes, _), text in zip(cases, descriptions, strict=True):
        for code, value in volumes.items():
            if value <= 0 or not value.is_finite():
                continue
            if rates[code].unit in {
                "шт",
                "стояк",
                "лампа",
                "МКД",
                "система",
            } and value != int(value):
                continue
            for scope in ("all", scale(text)):
                buckets[code, scope][group].append(value)
    output = []
    for (code, scope), groups in sorted(buckets.items()):
        if len(groups) < 5:
            continue
        typical = median_low([median_low(v) for v in groups.values()])
        rate = rates[code]
        output.append(
            {
                "code": code,
                "name": rate.name,
                "unit": rate.unit,
                "scope": scope,
                "groups": len(groups),
                "median": str(typical),
            }
        )
    return output


def outdoor_group(text, code):
    """Несколько мест наружного освещения. Количество ламп на опоре неизвестно."""
    return code in {"2-221", "2-245"} and bool(
        re.search(
            r"\b(?:опорах|столбах|фонари|фонарей|опоры|столбы)\b", text, re.IGNORECASE
        )
    )


def volume_basis_missing(code, source):
    """Медиана конкретной технологии применима, если на неё указывает сам вход."""
    text = " ".join(source.lower().replace("ё", "е").split())
    if code in {"2-218", "2-219"}:
        if code == "2-219":
            evidence = r"закрыт\w* светильник|под плафон|со стекл|с плафон"
        else:
            evidence = r"открыт\w* светильник|без (?:плафон|стекл)"
        if not re.search(evidence, text):
            return "Не указан открытый или закрытый тип светильника"
    if code == "2-220" and not re.search(
        r"\b(?:[тt]\s*(?:5|8|12)|g\s*13)\b|люминесцент|линейн\w* ламп", text
    ):
        return "Не указан линейный тип лампы"
    if code == "2-228" and not re.search(
        r"\b(?:модерниз|передел|переоборуд|перевести|перевод)", text
    ):
        return "Нет указания на переоборудование светильников"
    if code == "1-171" and not re.search(r"\b(?:покрас|окрас|перекрас|краск)", text):
        return "По признаку протечки нельзя определить площадь окраски"
    return None


def estimate_volumes(result, trace, source, profiles, location_profile=None):
    """Только вместо минимума. Не заменяем количество из текста, осмотра или фото."""
    from llm.estimator.estimate import money
    from llm.estimator.repair_scope import location_rule

    updates = []
    for line in result["works"]:
        if not line.get("minimum_applied") or line.get("quantity_source") != "estimate":
            continue
        code = line["work_id"]
        if sum(w["work_id"] == code for w in result["works"]) != 1:
            continue
        if len(result["works"]) == 1 and len(result["finding_details"]) == 1:
            local = location_rule(source, line, location_profile or {})
            if local:
                updates.append({"code": code, "before": line["quantity"], "profile": local})
                continue
        # Единичное упоминание изделия не означает партию. Для метража допустима общая медиана.
        scope = scale(source)
        outdoor = outdoor_group(source, code)
        # Для группового освещения без числа изделий проверяем отдельную подгруппу истории.
        collective = (
            code in {"2-218", "2-219", "2-220", "2-228"}
            and scope == "ordinary"
            and re.search(
                r"\b(?:освещен|свет\b|света\b|светильников|светильниками)",
                source,
                re.IGNORECASE,
            )
            and not re.search(
                r"\b(?:одн\w*|единственн\w*|1\s*шт|лампу|лампочку|светильника)\b",
                source,
                re.IGNORECASE,
            )
            and profiles.get((code, scope), {}).get("groups", 0) >= 15
        )
        if line["unit"] in {"шт", "стояк", "лампа"} and (
            (scope != "multiple" and not outdoor and not collective)
            or re.search(
                r"\b(?:одн[ауо]|один|1) (?:ламп|светильник|стояк)",
                source,
                re.IGNORECASE,
            )
            or re.search(r"\b(?:лампочка|лампа|светильник)\b", source, re.IGNORECASE)
        ):
            continue
        if line["unit"] not in {"шт", "стояк", "лампа", "м", "м2", "м3", "чел.-ч"}:
            continue
        # У дублирующихся строк ПЗР история собрана под меньшим кодом.
        # Для малой подгруппы наружного освещения устойчивее медиана всех групп.
        key = "2-221" if code == "2-245" else code
        rule = profiles.get((key, "all" if outdoor else scope))
        if not rule and line["unit"] in {"м", "м2", "м3", "чел.-ч"}:
            rule = profiles.get((code, "all"))
        if not rule or rule["name"] != line["name"] or rule["unit"] != line["unit"]:
            continue
        qty = Decimal(rule["median"])
        if (
            not qty.is_finite()
            or qty <= 0
            or qty == Decimal(line["quantity"])
            or rule["groups"] < (10 if outdoor else 5)
            or line["unit"] in {"шт", "стояк", "лампа"}
            and qty != int(qty)
        ):
            continue
        if reason := volume_basis_missing(code, source):
            trace.setdefault("skipped_volumes", []).append(
                {"code": code, "reason": reason, "median": str(qty)}
            )
            continue
        updates.append({"code": code, "before": line["quantity"], "profile": rule})
    for update in updates:
        code, rule = update["code"], update["profile"]
        line = next(w for w in result["works"] if w["work_id"] == code)
        qty = Decimal(rule["quantity"] if rule.get("scope") == "locations" else rule["median"])
        evidence = rule.get("evidence") or f"Медиана по {rule['groups']} группам аналогов ПЗР {code}"
        if rule.get("evidence"):
            result.setdefault("assumptions", []).append(evidence)
            result.update(requires_approval=True, calculation_complete_for_selected_works=False,
                          selected_works_total_rub=None)
            line.update(provisional=True, charged=False)
        line.update(
            quantity=str(qty),
            quantity_source="history",
            quantity_status="estimate",
            quantity_evidence=evidence,
            minimum_applied=False,
            amount_rub=money(qty * Decimal(line["unit_price_rub"])),
            note=evidence + ". Плановый объём.",
        )
        for check in result["finding_details"][line["finding_id"]].get(
            "quantity_review", []
        ):
            if check["work_id"] == code:
                check.update(minimum_applied=False, source="history")
    if updates:
        trace["planned_volumes"] = updates
        total = money(sum(Decimal(w["amount_rub"] or 0) for w in result["works"]))
        other = sum(
            Decimal(result.get(k) or 0)
            for k in ("materials_total_rub", "resources_total_rub")
        )
        full = money(Decimal(total) + other)
        result.update(
            works_total_rub=total, subtotal_priced_lines_rub=total, total_rub=full
        )
        if result.get("selected_works_total_rub") is not None:
            result["selected_works_total_rub"] = total
        if result.get("draft_basis"):
            result.update(provisional_total_rub=full)
        if "total_with_review_rub" in result:
            review = sum(
                Decimal(result.get(k) or 0)
                for k in ("materials_review_total_rub", "resources_review_total_rub")
            )
            result.update(total_with_review_rub=money(Decimal(full) + review))


def lamp_bases(ids, cases, materials):
    """Один голос на группу с известным типом цоколя и одной работой с лампами."""
    from collections import Counter

    from llm.estimator.material_history import owners

    votes = defaultdict(lambda: defaultdict(set))
    for task, (group, volumes, goods) in zip(ids, cases, strict=True):
        code = owners(volumes).get("лампа")
        if not code or not goods.get(("лампа", "шт")):
            continue
        for row in materials.get(task, []):
            if str(row[2]).strip().lower() != "лампа":
                continue
            for value in re.findall(
                r"(?<![а-яa-z0-9])(?:[еe][ -]?(?:14|27|40)|g[ -]?(?:13|5))(?!\d)",
                str(row[3]).lower(),
            ):
                votes[code][group].add(
                    value.replace("е", "e").replace("-", "").replace(" ", "")
                )
    profiles = {}
    for code, groups in votes.items():
        counts = Counter(next(iter(v)) for v in groups.values() if len(v) == 1)
        if not counts:
            continue
        base, n = counts.most_common(1)[0]
        if n >= 10 and n >= len(groups) * 0.75:
            profiles[code] = {"base": base, "support": n, "groups": len(groups)}
    return profiles
