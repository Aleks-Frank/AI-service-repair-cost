"""Дополнение плана по проверенной совместной встречаемости и расходу работ в группах АВР."""

import re
from collections import defaultdict
from decimal import Decimal
from statistics import median_low

from llm.estimator.compatibility import action_of, work_object
from llm.estimator.estimate import money
from llm.estimator.quantities import explicit_count
from llm.estimator.schemas import Finding
from rag.history import EXCLUDED_CODES

# Контекст связывает операции на одном изделии. Пара не должна дублировать цельную смену.
_COMPONENTS = (
    ("1-86", "1-87", r"доводчик", "closer"),
    ("2-241", "2-242", r"плафон", "shade"),
    ("2-231", "2-232", r"светильник", "fixture"),
)

# Если модель увидела только один из двух явно заявленных дефектов двери,
# возвращаем второй в поиск. Расценка и стоимость здесь не назначаются.
_DOOR_TASKS = (
    (r"стопор|ограничител", "ограничитель двери", "установка ограничителя двери"),
    (r"\bзам(?:ок|к[аиуое])\b", "дверной замок", "ремонт замка двери"),
    (r"доводчик", "дверной доводчик", "ремонт доводчика"),
    (r"ручк", "дверная ручка", "установка дверной ручки"),
)


def missing_door_task(source, findings):
    if len(findings) != 1 or not re.search(r"двер", source, re.IGNORECASE):
        return None
    if re.search(r"\b(?:или|либо|кроме|без|уже|не надо|не нужно|не требу|не замен|не устан|окн|окон|автомобил)", source, re.IGNORECASE):
        return None
    clauses = re.split(r"[.;!\n]+|\s+и\s+(?=заменить|установить|починить)", source, flags=re.IGNORECASE)
    tasks = {}
    for clause in clauses:
        if not re.search(r"неисправ|сломан|отсутств|заменить|установить|поменять|отремонтировать|починить|не работает", clause, re.IGNORECASE):
            continue
        kinds = [t for t in _DOOR_TASKS if re.search(t[0], clause, re.IGNORECASE)]
        if len(kinds) == 1:
            tasks[kinds[0]] = clause.strip()
    if len(tasks) != 2:
        return None
    original = findings[0]
    focus = f"{original.object_name} {original.operation}"
    missed = [t for t in tasks if not re.search(t[0], focus, re.IGNORECASE)]
    if len(missed) != 1:
        return None
    task = missed[0]
    clause = tasks[task]
    action = re.search(r"\b(?:заменить|поменять|установить|починить|отремонтировать)\b", clause, re.IGNORECASE)
    return Finding(
        finding_id="door_extra" if original.finding_id != "door_extra" else "door_extra2",
        object_name=task[1], visible_issue=clause[:700], image_numbers=[],
        search_queries=[task[2], clause[:200]], operation=clause[:200] if action else "",
        operation_status="confirmed" if action else "unknown",
    )


def bundle_profiles(cases, rates):
    """Один голос на группу. Расход и ошибка проверяются с исключением целой группы."""
    groups = defaultdict(lambda: defaultdict(list))
    for group, volumes, _ in cases:
        for code in volumes.keys() - EXCLUDED_CODES:
            if volumes[code] > 0:
                groups[code][group].append(volumes)
    profiles = []
    for code, members in sorted(groups.items()):
        companions = set().union(
            *(row.keys() for rows in members.values() for row in rows)
        )
        for other in sorted(companions - {code} - EXCLUDED_CODES):
            ratios = {}
            for group, rows in members.items():
                values = [row.get(other, 0) / row[code] for row in rows]
                if min(values) > 0:
                    ratios[group] = median_low(values)
            if len(ratios) < 3:
                continue
            error = omitted = Decimal(0)
            for group, rows in members.items():
                ratio = median_low([v for g, v in ratios.items() if g != group])
                error += sum(
                    abs(row[code] * ratio - row.get(other, 0)) for row in rows
                ) / len(rows)
                omitted += sum(
                    (row.get(other, Decimal(0)) for row in rows), Decimal(0)
                ) / len(rows)
            same = sum(
                all(row.get(other) == row[code] for row in rows)
                for rows in members.values()
            )
            profiles.append(
                {
                    "code": code,
                    "other": other,
                    "name": rates[code].name,
                    "other_name": rates[other].name,
                    "groups": len(members),
                    "together": len(ratios),
                    "equal": same,
                    "ratio": str(median_low(list(ratios.values()))),
                    "held_error": float(error),
                    "omitted_error": float(omitted),
                    "enabled": (
                        len(ratios) >= 8
                        and len(ratios) >= 0.7 * len(members)
                        and same >= 0.9 * len(ratios)
                        and error < omitted
                        and rates[code].unit == rates[other].unit == "шт"
                        and any({code, other} == {a, b} for a, b, *_ in _COMPONENTS)
                    ),
                }
            )
    return profiles


def replacement_parts(source, catalog):
    """Только явная замена. Не расширяем просьбу снять, отремонтировать или поставить новый прибор."""
    text = source.lower().replace("ё", "е")
    if re.search(
        r"\b(?:не|без|только|кроме|или|уже|выполнен\w*|заменили|поменяли)\b", text
    ):
        return
    for a, b, obj, kind in _COMPONENTS:
        if not re.search(
            r"\b(?:заменить|замена|поменять|сменить|смена)\s+(?:\w+\s+){0,3}" + obj,
            text,
        ):
            continue
        if kind == "fixture" and not re.search(r"уличн|наружн|на опор|на столб", text):
            continue
        if re.search(r"ламп|рычаг|тяг[аи]|шток|креплен|кронштейн|часть", text):
            continue
        if not {a, b} <= catalog.keys():
            continue
        parts = [catalog[a], catalog[b]]
        if any(
            not r.name
            or obj not in r.name.lower()
            or r.unit != "шт"
            or not r.unit_price
            or r.unit_price <= 0
            for r in parts
        ):
            continue
        if [action_of(r.name) for r in parts] != ["removal", "installation"]:
            continue
        if any(
            action_of(r.name) == "replacement"
            and obj in work_object(r.name)
            and (kind != "fixture" or re.search(r"уличн|наружн", r.name, re.IGNORECASE))
            for r in catalog.values()
        ):
            continue
        yield parts, kind


def complete_bundle(result, trace, source, catalog, rules):
    """Применять один раз до материалов, без каскадов, при отсутствии второго компонента."""
    lines = result["works"]
    if not lines or any(not w.get("amount_rub") or w["work_id"] in EXCLUDED_CODES for w in lines):
        return
    eligible = [w for w in lines if any(w["work_id"] == a for a, _ in rules)]
    if len(eligible) != 1:
        return
    line = eligible[0]
    code = line["work_id"]
    if len(lines) > 1 or len(result.get("finding_details", {})) > 1:
        # Дополняем одну явно названную замену доводчика рядом с другой фурнитурой.
        if code not in {"1-86", "1-87"} or any(
            w is not line and w["work_id"] not in {"1-56", "1-57", "1-294", "1-295"} for w in lines
        ):
            return
        if not re.search(r"\b(?:заменить|поменять|замена|сменить)\s+(?:\d+\s+)?(?:дверн\w+\s+)?доводчик", source, re.IGNORECASE):
            return
    if not line.get("amount_rub") or not line.get("quantity") or line["unit"] != "шт":
        return
    for parts, kind in replacement_parts(source, catalog):
        if code not in {r.code for r in parts}:
            continue
        other = next(r for r in parts if r.code != code)
        rule = rules.get((code, other.code))
        if not rule or rule["name"] != line["name"] or rule["other_name"] != other.name:
            continue
        qty = Decimal(line["quantity"])
        count = explicit_count(source, kind)
        if qty <= 0 or qty != int(qty) or (count and count.value != qty):
            continue
        note = (
            f"Замена по двум операциям ПЗР. Объёмы {code} и {other.code} совпали "
            f"в {rule['equal']} из {rule['groups']} групп истории."
        )
        added = {
            "work_id": other.code,
            "name": other.name,
            "unit": other.unit,
            "finding_id": line["finding_id"],
            "composition": other.work_composition or "",
            "unit_price_rub": str(other.unit_price),
            "section": other.section_title
            if hasattr(other, "section_title")
            else other.section.title,
            "source_row": other.source_row,
            "source_sheet": other.source_sheet,
            "norm_reference": other.norm_reference,
            "quantity": str(qty),
            "quantity_source": "history",
            "quantity_status": "estimate",
            "image_numbers": [],
            "minimum_applied": False,
            "quantity_evidence": note,
            "note": note,
            "reason": note,
            "provisional": True,
            "charged": False,
            "amount_rub": money(qty * Decimal(str(other.unit_price))),
        }
        lines.insert(lines.index(line) + int(parts[0] != other), added)
        result["alternatives"] = [
            w for w in result.get("alternatives", []) if w["work_id"] != other.code
        ]
        result["assumptions"].append(note)
        result["warnings"] = [
            w for w in result["warnings"] if "выбран только демонтаж" not in w
        ]
        total = money(sum(Decimal(w["amount_rub"]) for w in result["works"]))
        result.update(
            priced_lines=len(lines),
            works_total_rub=total,
            subtotal_priced_lines_rub=total,
            total_rub=total,
            provisional_total_rub=total,
            requires_approval=True,
            draft_basis="bundle",
            calculation_complete_for_selected_works=False,
            selected_works_total_rub=None,
        )
        if "total_with_review_rub" in result:
            result["total_with_review_rub"] = total
        trace["work_bundle"] = {"added": other.code, "rule": rule, "quantity": str(qty)}
        return
