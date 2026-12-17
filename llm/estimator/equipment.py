"""Доступ к месту ремонта и расчёт отдельного выезда техники без вызова модели."""

import re
from decimal import Decimal

from llm.estimator.equipment_catalog import AERIAL_PLATFORM

_EXPLICIT = re.compile(AERIAL_PLATFORM["match"], re.I)
_POLE = re.compile(r"\b(?:столб(?:а|е|у|ом|ы|ов|ах|ам|ами)?|опор(?:а|е|у|ой|ы|ах|ам|ами)?)\b", re.I)
_OUTDOOR = re.compile(r"фонар|уличн|наружн|придомов|во дворе", re.I)
_LIGHTING_WORK = re.compile(r"ламп|светильник|прожектор|освещени|фонар", re.I)
_LEVEL = r"(?:\d{1,2}(?:-?(?:м|ым|им|го|й))?|(?:перв|втор|трет|четв[её]рт|пят|шест|седьм|восьм|девят|десят)\w*)"
_BETWEEN = re.compile(
    rf"\bмежду\s+(?:этажами\b|{_LEVEL}\s*(?:этаж\w*\s*)?(?:и|[-–—/])\s*{_LEVEL}\s*этаж\w*)"
    rf"|\bмежэтаж\w*|\b(?:на\s+)?уровне\s+{_LEVEL}\s*этаж\w*", re.I)
_METRES = re.compile(
    r"(?:на\s+высоте|высот[аыеуой]+|отметк[ае])\s*(?:около|до|от|более|примерно)?\s*[:=+]?\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:м\b|метр\w*)"
    r"|(\d+(?:[.,]\d+)?)\s*(?:м\b|метр\w*)\s+(?:над|от)\s+(?:земл|пол|площадк)", re.I)
_HEIGHT = re.compile(r"\b(?:высот\w*|фасад\w*|кровл\w*|карниз\w*|под потолком|над лестниц\w*|над (?:лестничным )?прол[её]том|"
                     r"над (?:лестничным )?маршем|не дотянуться|не достать|люльк\w*|вышк\w*[- ]тур\w*)", re.I)
_WORKING_HEIGHT = re.compile(
    rf"(?:{_EXPLICIT.pattern})\w*\D{{0,15}}?(\d+(?:[.,]\d+)?(?:\s*[-–—]\s*\d+(?:[.,]\d+)?)?)\s*м\b", re.I)
_NEGATIVE = re.compile(
    rf"\bбез\s+(?:использования\s+)?(?:{_EXPLICIT.pattern})|"
    rf"(?:{_EXPLICIT.pattern})\w*\s+(?:здесь\s+)?не\s+(?:нуж|треб|подъед|проед|использ|подход)|"
    rf"не\s+(?:нуж\w*|треб\w*|использ\w*)\s+(?:{_EXPLICIT.pattern})|"
    r"нет\s+(?:места для )?подъезда\b|подъезд[а]?\s+(?:невозмож|нет)|нет доступа для техники|невозможно подъехать", re.I)
_QUESTION = re.compile(r"(?:нуж\w*|треб\w*)\s+ли\b|возможно|под вопросом|\?", re.I)
ACCESS_QUESTION = ("Какова высота точки работ от площадки, откуда к ней можно подойти, "
                   "какой способ доступа подтвердил мастер и возможен ли подъезд техники?")


def access_review(text: str) -> dict | None:
    """Сигнал к осмотру для любой работы. Номер этажа не задаёт рабочую высоту."""
    metres = _METRES.search(text)
    between = _BETWEEN.search(text)
    if not (metres or between or _HEIGHT.search(text) or _POLE.search(text) or _EXPLICIT.search(text)):
        return None
    return {"needs_review": True, "height_m": (metres[1] or metres[2]).replace(",", ".") if metres else None,
            "location_hint": between[0] if between else None, "question": ACCESS_QUESTION}


def equipment_requirements(works: list[dict], findings: dict[str, dict], description: str,
                           inspection: str = "") -> tuple[list[dict], list[str]]:
    """Одно требование на дефект. Стоимость высотного доступа без выбранного способа неизвестна."""
    requirements, warnings = [], []
    source = f"{description} {inspection}"
    single = len(findings) <= 1
    for fid, finding in findings.items():
        own = f"{finding.get('object_name', '')} {finding.get('visible_issue', '')}"
        text = f"{source} {own}" if single else own
        lines = [w for w in works if w["finding_id"] == fid]
        if not lines:
            continue

        def work_text(line):
            return f"{line['name']} {line.get('composition') or ''}"

        included = next((w for w in lines if _EXPLICIT.search(work_text(w))), None)
        lighting = next((w for w in lines if _LIGHTING_WORK.search(
            own if w["work_id"] == "1-282" else work_text(w))), None)
        line = included or lighting or lines[0]
        on_pole = bool(lighting and _POLE.search(text))
        # Упоминание только в пересказе модели не подтверждает заказ машины.
        explicit = _EXPLICIT.search(source) and (single or _EXPLICIT.search(own))
        statement = inspection if _EXPLICIT.search(inspection) else description
        if _NEGATIVE.search(source) or (explicit and _QUESTION.search(statement)):
            if explicit or on_pole or access_review(text):
                warnings.append(f"Для {fid} уточните способ доступа и необходимость техники. Выезд не начислен.")
            continue
        if explicit:
            evidence = "Автовышка указана в тексте заявки или осмотра."
        elif on_pole:
            evidence = "Освещение на опоре. Необходимость выезда требует подтверждения."
        elif lighting and re.search(r"фасад|кровл", text, re.I) and not _BETWEEN.search(text):
            evidence = "Наружное освещение на фасаде или кровле. Проверьте доступ."
        else:
            if lighting and _OUTDOOR.search(text):
                warnings.append(f"Для {fid} способ доступа к наружному освещению неизвестен. Проверьте, нужна ли автовышка.")
            continue
        height = _WORKING_HEIGHT.search(statement) if explicit else None
        requirements.append({
            **{k: AERIAL_PLATFORM[k] for k in ("name", "technical_name", "resource_type")},
            "equipment_code": "aerial_platform", "finding_id": fid, "work_id": line["work_id"],
            "purpose": f"Доступ для работы «{line['name'][:80]}»", "evidence": evidence,
            "quantity": None, "unit": None, "on_pole": on_pole,
            "pricing_status": "included_in_rate" if included else "not_priced",
            "needs_human_confirmation": not explicit, "status": "confirmed" if explicit else "probable",
            "working_height_m": height[1].replace(" ", "") if height else None,
        })
        if not included:
            warnings.append(f"Для {fid} требуется проверка тарифа автовышки, стоимость и единица тарификации не определены.")
    return requirements, warnings


def price_equipment(result: dict, tariff_rub: Decimal | None, unit: str = "шт",
                    units_per_order: Decimal = Decimal(1)) -> dict:
    """Один выезд на заявку. Подтверждённое требование и освещение на опоре входят в итог."""
    from llm.estimator.estimate import money

    entries = [r for r in result.get("equipment_requirements", [])
               if r["pricing_status"] == "not_priced" and r.get("equipment_code", "aerial_platform") == "aerial_platform"]
    if tariff_rub is None or not entries:
        return result
    if tariff_rub <= 0 or units_per_order <= 0 or not unit.strip():
        raise ValueError("Требуются положительные цена, количество и единица тарифа")
    item = max(entries, key=lambda r: (r["status"] == "confirmed", bool(r.get("on_pole"))))
    confirmed = item["status"] == "confirmed" or bool(item.get("on_pole"))
    amount = Decimal(money(tariff_rub * units_per_order))
    item.update(quantity=str(units_per_order), unit=unit, unit_price_rub=money(tariff_rub),
                amount_rub=money(amount), pricing_status="priced_by_tariff", included_in_total=confirmed)
    for extra in entries:
        if extra is not item:
            extra.update(pricing_status="shared_order", shared_with=item["finding_id"], included_in_total=False)
    base = Decimal(result.get("total_rub") or 0)
    with_review = Decimal(result.get("total_with_review_rub") or base)
    result.update(resources_total_rub=money(amount if confirmed else Decimal(0)),
                  resources_review_total_rub=money(Decimal(0) if confirmed else amount),
                  total_rub=money(base + amount if confirmed else base),
                  total_with_review_rub=money(with_review + amount))
    result["warnings"] = [w for w in result["warnings"] if "стоимость и единица тарификации не определены" not in w]
    if len(entries) > 1:
        result["warnings"].append("Учтён один выезд автовышки для нескольких дефектов. Проверьте число выездов.")
    return result
