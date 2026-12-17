"""Плановая калькуляция ремонта по ПЗР после выбора модели.

Обрабатывает только результат заявки. Ни акт, ни контрольная сумма, ни ID здесь не нужны.
Варианты для осмотра не суммируются. Выезд нельзя добавлять к стоимости ремонта по умолчанию.
"""

import re
from decimal import Decimal

from llm.estimator.compatibility import excluded_lamp_change, work_conflicts
from llm.estimator.estimate import make_estimate, money
from llm.estimator.quantities import explicit_count, stop_floor_count, work_product
from llm.estimator.repair_plan import forecast, has_repair, reconsider
from llm.estimator.replacement import (
    replacement_kind,
    replacement_options,
    valve_review_pairs,
)
from llm.estimator.work_bundles import replacement_parts
from llm.estimator.schemas import Finding, Observations, Selection
from llm.estimator.scope_review import explicit_title, normalized, unsupported_procedure
from rag.history import EXCLUDED_CODES
from rag.repair_context import local_heat_loss


class DraftUnavailable(RuntimeError):
    """Нет действующей расценки для предварительного расчёта."""

    def __init__(self, message, *, trace=None):
        super().__init__(message)
        self.trace = trace


def interrupted_case(description, image_count, inspection, error_code):
    observations = Observations(
        summary="Нужна проверка исходных данных заявки.",
        image_relation="unknown",
        findings=[],
        unknowns=["Сбой автоматического анализа. Требуется повторная проверка."],
    )
    selection = Selection(works=[], alternatives=[], unmatched_works=[], assumptions=[])
    estimate = make_estimate(selection, observations, [], description, image_count, inspection)
    estimate["analysis_error"] = error_code
    estimate["warnings"].append("Автоматический анализ не завершён. Повторите расчёт после проверки заявки.")
    return estimate, {
        "analysis_error": error_code,
        "observations": observations.model_dump(),
        "findings": {},
        "candidates": [],
        "raw_selection": [],
        "selection": selection.model_dump(),
    }


# Код, единица и название проверяются вместе. При смене редакции ПЗР не переносим
# смысл старого кода на другую операцию.
_RATES = {
    "1-56": ("шт", r"установка/замена ограничителя для двери"),
    "1-57": ("шт", r"установка ограничителя для двери .*арматур"),
    "2-190": ("стояк", r"удаление воздуха из системы теплоснабжения"),
    "2-183": ("шт", r"ревизия регуляторов перепада давления"),
    "2-218": ("шт", r"замена ламп .*в открытых светильниках"),
    "2-219": ("шт", r"замена ламп .*в закрытых светильниках"),
    "2-220": ("шт", r"смена ламп.*(?:g13|т8|t8)"),
    "2-224": ("шт", r"смена светильников.*светодиод"),
    "2-211": ("м", r"прокладка провода .*в трубе"),
    "2-214": ("м", r"прокладка провода .*кабель-канале"),
    "2-215": ("м", r"прокладка провода .*на провододержателях"),
}


def usable(rate):
    price = rate.unit_price
    return (
        price is not None
        and Decimal(str(price)).is_finite()
        and Decimal(str(price)) > 0
        and Decimal(money(price)) > 0
        and bool(rate.unit and rate.name)
    )


def matches(rate):
    unit, pattern = _RATES[rate.code]
    return rate.unit == unit and re.match(pattern, normalized(rate.name))


_NEGATIVE = re.compile(
    r"\b(?:не (?:надо|нужно|требуется|менять|устанавливать|заменять|поменять|прокладывать|проводить|заменить|установить)"
    r"|отмен\w*|без (?:ремонта|замены|ревизии)|уже (?:замен|установ)|заменили|произведен|выполнен)"
)


def _explicit_rates(text, catalog):
    """Используем тот же приоритет комплексной замены при потере ответа модели."""
    if not text or _NEGATIVE.search(text):
        return []
    rates = [r for r in catalog.values() if r.code not in {"1-282", "1-284", "3-1"}]
    for parts, _ in replacement_parts(text, catalog):
        return parts
    if pattern := explicit_title(text):
        found = [
            r
            for r in rates
            if re.search(pattern, r.name, re.IGNORECASE)
            and not unsupported_procedure(text, r.name)
            and not work_conflicts(text, "unknown", r.name)
        ]
        return found if len(found) == 1 else []
    if not re.match(
        r"^(?:прошу |нужно |необходимо |требуется )?(?:заменить|замена|поменять)\b",
        text,
    ):
        return []
    if re.search(r"\b(?:или|вместо|кроме|и|на опоре|на столбе)\b", text):
        return []
    finding = Finding(
        finding_id="review",
        object_name="По заявке",
        visible_issue=text[:700],
        operation=text[:200],
        image_numbers=[],
        search_queries=[text[:200]],
    )
    kind = replacement_kind(finding, text)
    if kind not in {"sink", "valve", "toilet", "bath", "fixture", "socket", "switch"}:
        return []
    options = replacement_options(kind, finding, text, rates)
    if options and (options.mode == "pair" or options.mode == "direct" and len(options.rates) == 1):
        return options.rates
    return []


def _broken_door_stop(text, details, support):
    """Стопор тамбура без указания двери требует подтверждения аналогами."""
    if re.search(
        r"\b(?:окн|окон|откид|ворот|лифт|мебел|шкаф|доводчик|петел|замок|замк|ручк|"
        r"автомобил|арматур|креплен|подтян|закреп|демонт|снять|не\b|уже|или\b|либо\b)",
        text,
    ) or any(d.get("environment") == "outdoor" for d in details.values()):
        return False
    item = r"(?:дверн\w* )?(?:стопор(?:а|ы|ов)?|ограничител(?:ь|я|и|ей))\b"
    defect = r"(?:сломан|неисправен|неисправны|поврежден|отсутствует|отсутствуют)\w*"
    if not re.search(rf"\b(?:{defect} {item}|{item} {defect})", text):
        return False
    return "двер" in text or (
        "тамбур" in text and support.get("1-56", 0) >= 3
        and support["1-56"] > support.get("1-57", 0)
    )


def scenario(text, details, support, inspection):
    """Один проверяемый вариант. Не выбираем первый результат векторного поиска."""
    if _NEGATIVE.search(text):
        return None
    if _broken_door_stop(text, details, support):
        return (
            "1-56",
            "stop",
            "Предполагается замена сломанного дверного ограничителя без усиления арматурой.",
        )
    if len(details) == 1 and not inspection and local_heat_loss(text):
        check = next(iter(details.values())).get("scope_review", {}).get("check_first", {})
        if check.get("work_id") == "2-190" and check.get("charged") is False:
            groups, hits = check.get("groups", 0), check.get("supporting_groups", 0)
            if groups >= 20 and groups >= hits >= 0.8 * groups:
                return (
                    "2-190",
                    "riser",
                    (
                        f"Если подтверждена воздушная пробка. В истории удаление воздуха встречалось в {hits} "
                        f"из {groups} групп. Проверьте причину и число стояков."
                    ),
                )
    if (
        re.search(
            r"\b(?:установить|поставить|заменить|установка|замена)\s+(?:дверн\w*\s+)?(?:стопор|ограничител)",
            text,
        )
        and "двер" in text
        and not re.search(r"окн|откид|не (?:поставить|установить|заменить)", text)
    ):
        reinforced = re.search(r"(?:с использованием|с применением|на) арматур", text)
        return (
            ("1-57" if reinforced else "1-56"),
            "stop",
            "Уточните исполнение ограничителя, способ крепления и число дверей.",
        )
    if re.search(r"ревизи[яюи]\b", text) and re.search(r"редуктор|регулятор\w* перепада давления", text):
        return (
            "2-183",
            None,
            "Только если это регулятор перепада давления и нужна именно ревизия. Замена не включена.",
        )
    if re.search(r"\b(?:замен|пролож|прокладк|поменя)", text) and re.search(r"\b(?:проводк|кабел)", text):
        routes = [
            code
            for code, pattern in (
                ("2-214", r"кабель[- ]?канал|гофр"),
                ("2-215", r"провододержател"),
                ("2-211", r"\bв трубе"),
            )
            if re.search(pattern, text)
        ]
        if len(routes) == 1:
            return (
                routes[0],
                None,
                "Проверьте длину и способ прокладки. Демонтаж отдельно не учтён.",
            )
    if re.search(
        r"\b(?:улиц|двор|опор|столб|фасад|наружн|уличн|прожектор|диодн\w* лент|подвесн|армстронг|грильято)",
        text,
    ):
        return None
    if any(d.get("environment") == "outdoor" for d in details.values()):
        return None
    if (
        re.match(
            r"^(?:прошу |нужно |необходимо |требуется )?(?:заменить|замена|поменять)\b",
            text,
        )
        and work_product(text) == "fixture"
        and not re.search(r"люминесцент|галоген|разрядн|\bили\b", text)
    ):
        return (
            "2-224",
            "fixture",
            "Если светильники с лампами накаливания или светодиодные. Уточните тип и количество.",
        )
    if ("ламп" in text or "освещен" in text) and not re.search(
        r"не в ламп|не замен|проводк|таймер|датчик|питан|во всем|на всех этаж|подсветк|автомат|щит",
        text,
    ):
        if not re.search(r"не гор|не свет|перегор|поменя|замен|восстанов", text):
            return None
        if re.search(r"\b(?:[тt]8|g13|люминесцентн\w* ламп)", text):
            code = "2-220"
        elif re.search(r"закрыт\w* светильник", text):
            code = "2-219"
        elif re.search(r"открыт\w* светильник", text):
            code = "2-218"
        elif re.search(r"холл|лестниц|тамбур|подъезд|коридор|\bмоп\b", text) and not re.search(
            r"цокол|\b[еe]\s*\d|\bg\w*\d|накаливан", text
        ):
            # Сведения о корпусе и цоколе отсутствуют. Это лишь вариант для проверки.
            lamps = {c: support.get(c, 0) for c in ("2-218", "2-219", "2-220")}
            best = max(lamps.values())
            if best < 3 or list(lamps.values()).count(best) != 1:
                return None
            code = max(lamps, key=lamps.get)
        else:
            return None
        return (
            code,
            "lamp",
            "Если требуется смена лампы. Проверьте цоколь, тип светильника и число ламп по каждому месту.",
        )
    return None


def _questions(text):
    """Условия для проверки. Указанная неисправность сама по себе не доказывает диагноз."""
    if re.search(r"слаб\w* напор|скачет давлен|из горячей.*холодн|из гвс.*холодн", text):
        yield (
            r"^ревизия регуляторов перепада давления|^очистка (?:вводных )?фильтров грубой очистки",
            "Где теряется давление или температура воды? Проверьте узел, регулятор и фильтры.",
        )
    if re.search(r"шум|свист|гудит", text) and re.search(r"клапан|отоплен|батаре", text):
        yield (
            r"^ревизия регуляторов перепада давления",
            "Определите источник шума. Подтверждена ли неисправность регулятора перепада давления?",
        )
    if re.search(r"воздух.*спус|спус\w* воздух|развоздушил", text) and re.search(r"батаре|отоплен|стояк", text):
        yield (
            r"^очистка вводных фильтров грубой очистки|^ревизия регуляторов перепада давления",
            "Что показала проверка циркуляции после спуска воздуха? Уточните участок и неисправный узел.",
        )
    if "освещен" in text and re.search(r"на всех этаж|во всем подъезд", text):
        yield (
            r"^ревизия щитов:|^смена пакетных выключателей",
            "Не работает вся линия? Уточните, есть ли неисправность щита или автомата.",
        )
    if re.search(r"стопор|ограничител", text) and "двер" in text:
        yield (
            r"^установка ограничителя для двери",
            "Нужна ли установка с использованием арматуры?",
        )
    if re.search(r"неисправен замок|сломан замок", text) and "двер" in text:
        yield (
            r"^смена дверного замка",
            "Уточните тип замка. Нужна ли замена вместо регулировки?",
        )
    if "провод" in text and re.search(r"убрать|снять|демонт", text):
        yield (
            r"^демонтаж (?:кабеля|провода)",
            "Проверьте тип крепления и измерьте длину провода.",
        )


def _options(details, catalog, text, chosen):
    """Цены за единицу взаимоисключающих вариантов. В итог не входят."""
    options = []
    seen = {*chosen, "1-282", "1-284", "3-1"}

    def add(fid, rate, question):
        if rate.code in seen or excluded_lamp_change(text, rate.name):
            return
        seen.add(rate.code)
        options.append(
            {
                "finding_id": fid,
                "work_id": rate.code,
                "name": rate.name,
                "unit": rate.unit,
                "unit_price_rub": str(rate.unit_price),
                "question": question,
                "charged": False,
            }
        )

    for fid, detail in details.items():
        review = detail.get("scope_review", {})
        for item in review.get("options", []):
            code = item["work_id"]
            rate = catalog.get(code)
            if rate and rate.name == item["name"]:
                add(fid, rate, review["question"])
        if review.get("reason") == "leak_diagnosis" and "потол" in normalized(detail.get("object", "")):
            for code in detail.get("catalog_matches", []):
                rate = catalog.get(code)
                if rate and normalized(rate.name).startswith("ремонт штукатурки потолков"):
                    add(
                        fid,
                        rate,
                        "После устранения источника течи проверьте, повреждена ли штукатурка потолка. "
                        "Уточните материал основания, раствор, толщину слоя и площадь.",
                    )
    if (
        re.search(r"\b(?:кран|вентил|редуктор|воздухоотводчик|арматур)", text)
        and re.search(r"протеч|теч|капа|бежит", text)
        and not _NEGATIVE.search(text)
    ):
        # Группируем только совместимые комплекты, без смешивания Ду и типа соединения.
        for pair in valve_review_pairs(text, catalog.values()):
            codes = " + ".join(r.code for r in pair)
            cost = money(sum(Decimal(str(r.unit_price)) for r in pair))
            for rate in pair:
                add(
                    "review",
                    rate,
                    f"Если подтверждена замена, проверьте соединение и Ду. "
                    f"Демонтаж и установка {codes} вместе {cost} ₽ за изделие. Выберите только одну пару.",
                )
    for pattern, question in _questions(text):
        for rate in catalog.values():
            if re.search(pattern, rate.name, re.IGNORECASE):
                add("review", rate, question)
    return options


def complete_draft(result, trace, description, rates, *, inspection="", history_hits=()):
    """Восстановить работы до подбора материалов. Исходный выбор остаётся в trace."""
    text = normalized(inspection or description)
    if not text and len(result.get("finding_details", {})) == 1:
        photo = next(iter(result["finding_details"].values()))
        text = normalized(f"{photo.get('object', '')} {photo.get('symptom', '')}")
    support = {s.code: s.support for s in history_hits or ()}
    if result.get("draft_basis") and has_repair(result):
        return
    correction = reconsider(text, result, support) if result.get("works") and not inspection else None
    if not correction and (has_repair(result) or "works" not in result):
        return
    catalog = {r.code: r for r in rates if usable(r)}
    details = result.setdefault("finding_details", {})
    statuses = result.setdefault("finding_statuses", {})
    pending = [w for w in result["works"] if w["work_id"] not in EXCLUDED_CODES]
    # Сохранить исходное решение, в том числе причину отклонения единицы измерения.
    base = [dict(w) for w in result["works"]]
    lines = []
    kind = "unit"
    if correction and not _NEGATIVE.search(text):
        unit, pattern, reason = correction
        choices = [
            r
            for r in catalog.values()
            if r.code not in EXCLUDED_CODES
            and r.unit == unit
            and re.match(pattern, normalized(r.name))
            and not excluded_lamp_change(text, r.name)
        ]
        if len(choices) == 1:
            kind = "revision"
            rate = choices[0]
            product = work_product(rate.name, text)
            count = explicit_count(text, product) if product else None
            old = pending[0]
            if not count and old.get("quantity_status") in {"counted", "confirmed"}:
                return
            lines.append((rate, old["finding_id"], count, reason + "."))
    if not lines and has_repair(result):
        return
    if not lines and len(pending) == 1:
        old = pending[0]
        rate = catalog.get(old["work_id"])
        if (
            rate
            and rate.name == old["name"]
            and rate.unit == old["unit"]
            and not excluded_lamp_change(text, rate.name)
        ):
            lines.append(
                (
                    rate,
                    old["finding_id"],
                    None,
                    "Цена за одну единицу до замера. " + (old.get("note") or ""),
                )
            )
    if (
        not lines
        and not pending
        and len(details) <= 1
        and (not any(d.get("environment") == "outdoor" for d in details.values())
             or any(replacement_parts(text, catalog)))
    ):
        fid = next(iter(details), "review")
        for rate in _explicit_rates(text, catalog):
            kind = "conditional"
            product = work_product(rate.name, text)
            count = (
                explicit_count(text, product, inspection=bool(inspection) or product == "riser")
                if product
                else None
            )
            lines.append(
                (
                    rate,
                    fid,
                    count,
                    "Операция указана в тексте. Проверьте соответствие условиям ПЗР.",
                )
            )
    if not lines:
        proposal = scenario(text, details, support, inspection) if not pending and len(details) <= 1 else None
        if proposal and proposal[0] in catalog and matches(catalog[proposal[0]]):
            code, product, reason = proposal
            rate = catalog[code]
            if not excluded_lamp_change(text, rate.name):
                kind = "conditional"
                fid = next(iter(details)) if len(details) == 1 else "review"
                count = (
                    explicit_count(text, product, inspection=bool(inspection) or product == "riser")
                    if product
                    else None
                )
                lines.append((rate, fid, count, reason))
    if not lines and text and not _NEGATIVE.search(text):
        prediction = forecast(text, details, catalog, support, trace)
        if prediction:
            chosen, assumption = prediction
            kind = "forecast"
            fid = next(iter(details)) if len(details) == 1 else "plan"
            for rate in chosen:
                product = work_product(rate.name, text)
                count = (
                    explicit_count(text, product, inspection=bool(inspection) or product == "riser")
                    if product
                    else None
                )
                reason = "Плановое допущение. " + assumption + "."
                if support.get(rate.code):
                    reason += f" Код встречается в {support[rate.code]} похожих обращениях."
                lines.append((rate, fid, count, reason))
    if not lines:
        # Не заменяем отсутствующий прогноз выходом, произвольной работой или фиктивным часом.
        if any(w.get("fallback_reason") and w["work_id"] == "1-282" for w in base):
            return
        raise DraftUnavailable("Нет совместимой работы для плановой калькуляции", trace=trace)

    priced = []
    for rate, fid, count, reason in lines:
        floor_count = stop_floor_count(text) if rate.code == "1-56" and not count else None
        qty = Decimal(count.value if count else floor_count or 1)
        if floor_count:
            reason += f" Планово по одному ограничителю на каждый из {floor_count} перечисленных этажей."
        note = reason
        if not count and not floor_count:
            note += f" В расчёте условно 1 {rate.unit}. Требуется проверка объёма."
        price = Decimal(str(rate.unit_price))
        priced.append(
            {
                "work_id": rate.code,
                "name": rate.name,
                "unit": rate.unit,
                "unit_price_rub": str(price),
                "composition": rate.work_composition or "",
                "section": rate.section_title if hasattr(rate, "section_title") else rate.section.title,
                "source_row": rate.source_row,
                "source_sheet": rate.source_sheet,
                "norm_reference": rate.norm_reference,
                "finding_id": fid,
                "image_numbers": [],
                "quantity": str(qty),
                "quantity_status": "needs_confirmation",
                "minimum_applied": not count and not floor_count,
                "quantity_evidence": count.evidence if count else (reason if floor_count else ""),
                "quantity_source": ("inspection" if inspection else "description") if count else "estimate",
                "amount_rub": money(price * qty),
                "note": note,
                "reason": reason,
                "provisional": True,
                "charged": False,
            }
        )
        statuses[fid] = "needs_review"
        detail = details.setdefault(
            fid,
            {
                "object": "Заявка",
                "symptom": "Требуется уточнение",
                "questions": [],
                "operation_status": "unknown",
                "possible_operations": [],
                "environment": "unknown",
            },
        )
        detail.update(status="needs_review", resolution="planned_repair")
        detail.setdefault("draft_codes", []).append(rate.code)
        detail.setdefault("operation", rate.name)
        detail["questions"] = list(dict.fromkeys([*detail.get("questions", []), reason]))

    works_total = sum(Decimal(w["amount_rub"]) for w in priced)
    total = works_total + sum(Decimal(result.get(k) or 0) for k in ("materials_total_rub", "resources_total_rub"))
    review = sum(Decimal(result.get(k) or 0) for k in ("materials_review_total_rub", "resources_review_total_rub"))
    prior_total = result.get("total_rub")
    codes = [w["work_id"] for w in priced]
    result.update(
        works=priced,
        priced_lines=len(priced),
        subtotal_priced_lines_rub=money(works_total),
        selected_works_total_rub=None,
        calculation_complete_for_selected_works=False,
        works_total_rub=money(works_total),
        total_rub=money(total),
        provisional_total_rub=money(total),
        total_with_review_rub=money(total + review),
        materials_priced=False,
        requires_approval=True,
        draft_basis=kind,
        unpriced_works=base,
        review_options=_options(details, catalog, text, codes),
    )
    if kind == "revision":
        result["unpriced_works"] = [w for w in base if not w.get("amount_rub")]
    trace["prior_warnings"] = result["warnings"]
    trace["prior_unmatched"] = result["unmatched_works"]
    result["warnings"] = [s for s in result["warnings"] if not s.startswith("Для ")]
    result["warnings"].append("Плановая калькуляция по предполагаемому способу ремонта.")
    if kind == "conditional" and not base:
        # Обоснование отказа модели может противоречить условиям выбранной по ПЗР работы.
        trace["prior_assumptions"] = result["assumptions"]
        result["assumptions"] = []
    result["assumptions"] = list(dict.fromkeys([*result["assumptions"], *(w["reason"] for w in priced)]))
    if len(details) == 1:
        result["unmatched_works"] = []
    result["summary"] = "План работ. " + " + ".join(w["name"] for w in priced)
    trace["draft"] = {
        "basis": kind,
        "codes": codes,
        "charged": False,
        "prior_total_rub": prior_total,
        "prior_works": base,
    }
