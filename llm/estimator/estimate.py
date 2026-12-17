"""Детерминированная проверка выбора модели и расчёт сметы (без LLM, только правила и Decimal).

Здесь модель уже ничего не решает. Код проверяет каждый её выбор:
  * код расценки есть среди кандидатов RAG для этого дефекта — иначе отклоняем;
  * объём подтверждён: цитатой из описания или подсчётом предметов на фото;
  * единица объёма совпадает с единицей расценки;
  * «смена» не дублируется отдельными «демонтажем» и «установкой» того же узла.
Стоимость = объём × цена из БД. Количество штучных изделий (лампы, светильники, краны) берётся из
осмотра мастера, числа при самом изделии в описании или подсчёта на фото; иначе — минимум 1 шт
(плановая калькуляция нужна с суммой; число при другом предмете, «2-х столбах», не принимается).
Для непрерывных объёмов (м², м, чел.-ч) допускается оценка с пометкой «проверьте»; если модель объём
не указала — минимум (1 единица расценки) с пометкой. Если указанный объём не прошёл проверку
(неверная единица, слишком большая оценка), сумма остаётся пустой.
Раздел «Материалы» добавляется функцией attach_materials (строки готовит llm/estimator/materials.py).
"""

import csv
import io
import re
from decimal import ROUND_HALF_UP, Decimal

from rag.normalizers import normalize_unit
from llm.estimator.compatibility import action_of, number_counts_object
from llm.estimator.quantities import explicit_count, mentions_count, work_product
from llm.estimator.schemas import Observations, Selection, WorkChoice

# Единицы, которые разрешено «считать по фото» — отдельные различимые предметы.
COUNTABLE_UNITS = {"шт", "лампа", "прибор", "счетчик", "узел", "стояк"}
# Верхняя граница объёма, оценённого моделью (в единицах позиции): большие объёмы по фото
# без масштаба не оцениваются — их должен задать сметчик.
ESTIMATE_LIMIT = Decimal(50)
# Объём по умолчанию, если модель его не указала (1 м², 1 м, 1 шт, 1 чел.-ч): нижняя оценка,
# чтобы в смете была сумма; сметчик уточняет её.
MIN_QUANTITY = Decimal(1)


def normalized_text(text: str) -> str:
    """Приводит текст к виду для сравнения: нижний регистр, «ё» -> «е», одиночные пробелы.

    Принимает: text — исходный текст.
    Возвращает: нормализованную строку.
    """
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def money(value: Decimal | str) -> str:
    """Округляет сумму до копеек по правилам бухгалтерии (половина — вверх).

    Принимает: value — число.
    Возвращает: строку с двумя знаками после точки.
    """
    return str(Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


# Статус подтверждения объёма по источнику (поле quantity_status строки сметы).
QUANTITY_STATUS = {"inspection": "confirmed", "description": "confirmed", "visible_count": "counted",
                   "estimate": "estimate"}


def measure_in_quote(quote: str, quantity: Decimal, unit: str) -> bool:
    """Запись номера этажа и сечения провода не подтверждает погонные или квадратные метры."""
    units = {
        "м": r"(?:пог\.?\s*)?(?:м|метр(?:а|ов)?)",
        "м2": r"(?:м\s*[²2]|кв\.?\s*м|квадратн\w* метр\w*)",
        "м3": r"(?:м\s*[³3]|куб\.?\s*м|кубическ\w* метр\w*)",
    }
    if unit not in units:
        return False
    pattern = rf"(?<![\w.,№-])(\d+(?:[.,]\d+)?)\s*{units[unit]}(?!\w)"
    for m in re.finditer(pattern, quote, re.I):
        if unit == "м" and re.match(r"\s*[²³23]\b", quote[m.end():]):
            continue
        if re.search(r"(?:\d\s*[-–—]\s*|высот\w*\s+)$", quote[:m.start()], re.I):
            continue
        if Decimal(m[1].replace(",", ".")) == quantity:
            return True
    return False


def checked_quantity(choice: WorkChoice, item: dict, description: str, image_count: int,
                     inspection: str = "", *, single: bool = True) -> tuple[Decimal | None, str | None]:
    """Проверяет объём, предложенный моделью; неподтверждённый объём не принимается.

    Принимает:
        choice — выбор модели (объём, единица, источник, цитата);
        item — кандидат-расценка (нужны единица измерения и наименование);
        description — исходное описание заявки;
        image_count — сколько фото в заявке;
        inspection — текст осмотра мастера ("" — осмотра нет).
    Возвращает: кортеж (объём или None, пояснение, почему объём не принят, или None).
    """
    # Не переносим общий объём на каждый из нескольких дефектов. Сумма из текста
    # относится к изделию, а не к каждой фотографии или к числу опор.
    kind = work_product(item["name"], inspection or description)
    if (single and kind and item["unit"] in COUNTABLE_UNITS
            and (action_of(item["name"]) in {"replacement", "removal", "installation", "venting", "reprogramming"}
                 or (kind == "filter" and action_of(item["name"]) == "cleaning")
                 or kind == "closer" or item["unit"] == "лампа" or action_of(item["name"]) == "sealing")):
        for source, text in (("inspection", inspection), ("description", description)):
            count = explicit_count(text, kind, inspection=source == "inspection")
            if count:
                choice.quantity_source = source
                choice.quantity_evidence = count.evidence
                choice.image_numbers = []
                return Decimal(count.value), None
            if mentions_count(text, kind):
                # Цитата «10 ламп» из «из 10 ламп перегорели две» не подтверждает замену десяти.
                if choice.quantity_source == "visible_count":
                    break
                return None, "Количество изделий в тексте неоднозначно, уточните объём."
            if source == "inspection" and choice.quantity_source == "inspection":
                break
    if choice.quantity is None or choice.quantity_source == "unknown":
        return None, "Объём не определён по исходным данным."
    quantity = Decimal(str(choice.quantity))
    # Единицы сравниваем после той же нормализации, что и в справочнике («мп» = «м» и т.п.).
    if normalize_unit(choice.quantity_unit) != item["unit"]:
        return None, "Единица объёма не совпадает со справочником; пересчёт не выполнен."

    if choice.quantity_source in ("description", "inspection"):
        # Цитата должна дословно встречаться в описании (или в осмотре), а число — в цитате и
        # относиться к объекту работы («2-х столбах» — не количество ламп).
        # Пунктуацию и кавычки по краям убираем: модель часто цитирует с точкой на конце.
        source_text = inspection if choice.quantity_source == "inspection" else description
        quote = choice.quantity_evidence.strip().strip(" .,;:!?\"'«»")
        numbers = [Decimal(s.replace(",", ".")) for s in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?", quote)]
        if item["unit"] in {"м", "м2", "м3"}:
            if (not quote or normalized_text(quote) not in normalized_text(source_text)
                    or not measure_in_quote(quote, quantity, item["unit"])
                    or not measure_in_quote(source_text, quantity, item["unit"])):
                return None, "В источнике не подтверждён размер в единицах работы, требуется замер."
        elif (not quote or normalized_text(quote) not in normalized_text(source_text) or quantity not in numbers
                or not number_counts_object(quote, float(quantity), "Смена стояков" if kind == "riser" else item["name"])):
            # Цитаты с числом объекта нет — модель на деле оценила объём: проверяем его как оценку.
            choice.quantity_source = "estimate"
    if choice.quantity_source == "estimate" and item["unit"] in COUNTABLE_UNITS:
        # Штучные изделия «на глаз» не оцениваются: без числа в заявке или подсчёта на фото количество
        # считается неуказанным — make_estimate подставит минимум 1 шт, а не догадку модели
        # (например, по числу столбов или этажей).
        choice.quantity_source = "unknown"
        return None, "Количество изделий не указано."
    if choice.quantity_source == "estimate":
        # Оценка модели: принимается с обоснованием и в разумных пределах, в смете помечается.
        if not choice.quantity_evidence.strip():
            return None, "Для оценки объёма нет обоснования."
        if quantity > ESTIMATE_LIMIT:
            return None, "Оценённый объём слишком велик для оценки по фото; объём задаёт сметчик."
    elif choice.quantity_source == "visible_count":
        # По фото без масштаба можно только посчитать предметы, но не измерить метры.
        if item["unit"] not in COUNTABLE_UNITS:
            return None, "По фото разрешён только счёт отдельных предметов; размеры не оцениваются."
        if quantity != quantity.to_integral_value():
            return None, "Видимое количество предметов должно быть целым."
        if not choice.quantity_evidence.strip() or not choice.image_numbers or any(
            n < 1 or n > image_count for n in choice.image_numbers
        ):
            return None, "Нет корректной ссылки на фото для подсчёта предметов."
    return quantity, None


def _action(name: str) -> str:
    """Определяет тип операции по началу наименования расценки.

    Принимает: name — наименование работы.
    Возвращает: "replacement" (смена/замена), "removal" (демонтаж/снятие/разборка),
        "installation" (установка/монтаж) или "other".
    """
    name = normalized_text(name)
    if re.match(r"смена\b|замена\b", name):
        return "replacement"
    if re.match(r"демонтаж\b|снятие\b|разборка\b", name):
        return "removal"
    if re.match(r"установка\b|монтаж\b", name):
        return "installation"
    return "other"


def make_estimate(
    selection: Selection, observations: Observations, candidates: list[dict], description: str, image_count: int,
    inspection: str = "",
) -> dict:
    """Проверяет выбор модели и собирает черновик сметы.

    Принимает:
        selection — выбор работ моделью (этап 2);
        observations — найденные дефекты (этап 1);
        candidates — кандидаты из RAG (только из них можно выбирать);
        description — описание заявки; image_count — число фото;
        inspection — текст осмотра мастера ("" — осмотра нет).
    Возвращает: словарь сметы: основные работы, альтернативы, суммы, предупреждения.
    """
    allowed = {item["work_id"]: item for item in candidates}
    known_findings = {finding.finding_id for finding in observations.findings}
    # При разных изделиях в одной заявке число можно отнести к единственному дефекту
    # с такой операцией. Для двух дефектов одного вида общий объём не размножаем.
    kinds = {f.finding_id: work_product(f.operation) for f in observations.findings}
    warnings: list[str] = []
    main: list[dict] = []
    alternatives: list[dict] = []
    rejected: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for bucket, choices in (("main", selection.works), ("alternative", selection.alternatives)):
        target = main if bucket == "main" else alternatives
        for choice in choices:
            item = allowed.get(choice.work_id)
            # Защита от «выдуманных» кодов: расценка должна быть кандидатом именно для этого дефекта.
            if item is None or choice.finding_id not in known_findings or choice.finding_id not in item["finding_ids"]:
                rejected.append(choice.model_dump())
                warnings.append(f"Позиция {choice.work_id} отклонена: нет в кандидатах для указанного дефекта.")
                continue
            key = (choice.finding_id, choice.work_id)
            if key in seen:
                warnings.append(f"Повтор {choice.work_id} для {choice.finding_id} исключён.")
                continue
            seen.add(key)

            kind = kinds[choice.finding_id]
            unique_object = (kind and kind == work_product(item["name"], inspection or description)
                             and all(kinds.values()) and list(kinds.values()).count(kind) == 1)
            quantity, note = checked_quantity(choice, item, description, image_count, inspection,
                                              single=len(known_findings) == 1 or bool(unique_object))
            minimum = False

            # WorkChoice уже содержит общий объём работы по дефекту.
            if quantity is not None and choice.quantity_source == "visible_count":
                note = "Объём по видимому количеству на фото; фактическое выполнение не подтверждено."
            elif quantity is not None and choice.quantity_source == "estimate":
                note = f"Объём оценён по фото и описанию ({choice.quantity_evidence.strip()}) — проверьте."
            elif quantity is None and (choice.quantity is None or choice.quantity_source == "unknown"):
                # Модель объём не указала — подставляем минимум (отклонённый проверкой объём не заменяем).
                quantity = MIN_QUANTITY
                minimum = True
                choice.quantity_source = "estimate"
                choice.quantity_evidence = ""
                note = f"Объём не указан — подставлен минимум {MIN_QUANTITY} {item['unit']}, проверьте."
            if item["data_issues"]:
                warnings.append(f"{item['work_id']}: замечания к данным справочника — {'; '.join(item['data_issues'])}")
            target.append({
                **{k: item[k] for k in ("work_id", "name", "composition", "unit", "unit_price_rub",
                                        "norm_reference", "source_sheet", "source_row")},
                "finding_id": choice.finding_id,
                "reason": choice.reason,
                "quantity": str(quantity) if quantity is not None else None,
                "minimum_applied": minimum,
                "quantity_source": choice.quantity_source if quantity is not None else "unknown",
                # confirmed (осмотр/описание), counted (фото), estimate (оценка или минимум) или
                # needs_confirmation (объём не принят проверкой).
                "quantity_status": QUANTITY_STATUS.get(choice.quantity_source, "needs_confirmation")
                if quantity is not None else "needs_confirmation",
                "quantity_evidence": choice.quantity_evidence,
                "image_numbers": choice.image_numbers,
                # Стоимость = объём × цена из БД; цена от модели никогда не берётся.
                "amount_rub": money(quantity * Decimal(item["unit_price_rub"])) if quantity is not None else None,
                "note": note,
            })

    # Модель иногда кладёт единственный подходящий вариант в альтернативы, а основной оставляет
    # пустым. Тогда первая альтернатива этого дефекта становится основной — с пометкой для сметчика.
    for finding_id in known_findings - {line["finding_id"] for line in main}:
        promoted = next((line for line in alternatives if line["finding_id"] == finding_id), None)
        if promoted:
            alternatives.remove(promoted)
            promoted["note"] = "Модель предложила как альтернативу; основной вариант не был выбран — проверьте."
            main.append(promoted)
            warnings.append(f"{promoted['work_id']} перенесена из альтернатив в основной вариант для {finding_id}.")

    # «Смена» обычно уже включает демонтаж и установку. Если для того же дефекта выбраны
    # и смена, и отдельные демонтаж/установка — последние выносим в альтернативы.
    replacements = {line["finding_id"]: line for line in main if _action(line["name"]) == "replacement"}
    filtered = []
    for line in main:
        replacement = replacements.get(line["finding_id"])
        kind = _action(line["name"])
        composition = normalized_text(replacement["composition"]) if replacement else ""
        overlap = (kind == "removal" and re.search(r"сняти|демонтаж|отсоедин|разбор", composition)) or (
            kind == "installation" and re.search(r"установ|монтаж|присоедин", composition)
        )
        if replacement and overlap:
            line["note"] = f"Возможное пересечение с {replacement['work_id']}; исключено из основной суммы."
            alternatives.append(line)
            warnings.append(f"{line['work_id']} вынесена в альтернативы: проверьте состав {replacement['work_id']}.")
        else:
            filtered.append(line)
    main = filtered

    # Два дефекта могут ссылаться на одно общее число. Не размножаем его
    # по строкам и далее по материалам. У демонтажа и установки разные действия.
    groups = {}
    for line in main:
        if line["quantity_status"] != "confirmed" or line["unit"] not in COUNTABLE_UNITS:
            continue
        kind = work_product(line["name"], inspection or description)
        if kind:
            groups.setdefault((kind, action_of(line["name"]), line["quantity_source"]), []).append(line)
    for (kind, _, source), lines in groups.items():
        if len(lines) < 2:
            continue
        text = inspection if source == "inspection" else description
        total = explicit_count(text, kind, inspection=source == "inspection")
        if total and sum(Decimal(line["quantity"]) for line in lines) > total.value:
            message = f"Уточните распределение общего количества «{total.evidence}» между работами."
            warnings.append(message)
            for line in lines:
                line.update(quantity=None, quantity_status="needs_confirmation", quantity_source="unknown",
                            amount_rub=None, note=message)

    # Неполная замена: для дефекта выбран только демонтаж, без установки и без «смены».
    # Маленькая модель так ошибается часто (снимает старое, но «забывает» поставить новое).
    # Работы не добавляем сами — подсказываем сметчику подходящие коды из кандидатов.
    for finding_id in known_findings:
        lines = [line for line in main if line["finding_id"] == finding_id]
        kinds = {_action(line["name"]) for line in lines}
        if "removal" in kinds and not kinds & {"installation", "replacement"}:
            # Предлагаем только работы с тем же объектом: общий «корень» (первые 5 букв)
            # у слов наименования — «Демонтаж раковин» -> «Смена раковин», но не «Установка дверей».
            stems = {word[:5] for line in lines if _action(line["name"]) == "removal"
                     for word in re.findall(r"[а-я]{5,}", normalized_text(line["name"]))[1:]}
            options = [f"{item['work_id']} «{item['name']}»" for item in candidates
                       if finding_id in item["finding_ids"]
                       and _action(item["name"]) in {"installation", "replacement"}
                       and stems & {word[:5] for word in re.findall(r"[а-я]{5,}", normalized_text(item["name"]))}]
            if options:
                warnings.append(f"Для {finding_id} выбран только демонтаж. Если требуется замена, добавьте: {', '.join(options)}.")

    priced =[line for line in main if line["amount_rub"] is not None]
    subtotal = money(sum((Decimal(line["amount_rub"]) for line in priced), Decimal("0"))) if priced else None
    uncovered = known_findings - {line["finding_id"] for line in main}
    for finding_id in sorted(uncovered):
        warnings.append(f"Для {finding_id} основной вариант работ не выбран; полный расчёт отсутствует.")
    complete = bool(main) and len(priced) == len(main) and not selection.unmatched_works and not rejected and not uncovered

    return {
        "status": "draft",
        "summary": observations.summary,
        "image_relation": observations.image_relation,
        "catalog": "pzr_pricing.rates",
        "works": main,
        "alternatives": alternatives,
        "unmatched_works": selection.unmatched_works,
        "unknowns": observations.unknowns,
        "assumptions": selection.assumptions,
        "warnings": list(dict.fromkeys(warnings)),  # без повторов, с сохранением порядка
        "rejected_choices": rejected,
        "priced_lines": len(priced),
        "subtotal_priced_lines_rub": subtotal,
        "selected_works_total_rub": subtotal if complete else None,
        "calculation_complete_for_selected_works": complete,
        # Раздел «Материалы» заполняет attach_materials; без него смета — только работы.
        "materials_priced": False,
        "materials": [],
        "materials_not_found": [],
        "works_total_rub": subtotal,
        "materials_total_rub": None,
        "total_rub": subtotal,
    }


def attach_materials(result: dict, lines: list[dict], not_found: list[dict]) -> dict:
    """Добавляет в смету раздел «Материалы», итоги и предупреждения по материалам.

    Итог считается только по строкам, где известны и количество, и цена; строки без суммы
    видны в смете, но в итог не входят (как и работы без подтверждённого объёма).

    Принимает:
        result — смета из make_estimate (изменяется на месте);
        lines — строки материалов из materials.price_materials;
        not_found — потребности, для которых товар не подобран.
    Возвращает: ту же смету.
    """
    priced = [line for line in lines if line["amount_rub"] is not None]
    materials_total = money(sum((Decimal(line["amount_rub"]) for line in priced), Decimal("0"))) if priced else None
    works_total = result["works_total_rub"]
    parts = [Decimal(value) for value in (works_total, materials_total) if value is not None]
    warnings = list(result["warnings"])
    for line in lines:
        warnings += [f"Материал «{line['need']}» ({line['work_id']}): {text}." for text in line["warnings"]]
    for item in not_found:
        warnings.append(f"Материал «{item['query']}» ({item['work_id']}) не подобран: {item['reason']}.")
    result.update(
        materials_priced=True,
        materials=lines,
        materials_not_found=not_found,
        materials_total_rub=materials_total,
        total_rub=money(sum(parts, Decimal("0"))) if parts else None,
        warnings=list(dict.fromkeys(warnings)),
    )
    return result


# --- Экспорт -------------------------------------------------------------------------


def estimate_csv(result: dict) -> str:
    """Формирует CSV для Excel (разделитель «;», BOM для корректной кириллицы).

    Принимает: result — смета из make_estimate.
    Возвращает: текст CSV.
    """
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["Вариант", "Код", "Работа", "Ед.", "Объём", "Цена, руб.", "Сумма, руб.", "Основание", "Примечание", "Лист", "Строка"])

    def safe(value: object) -> str:
        """Защита от «формул» в ячейках Excel: значения, начинающиеся с = + - @, экранируются."""
        text = "" if value is None else str(value)
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    main_label = "Предварительно, не начислять" if result.get("draft_basis") else "Основной"
    for label, lines in ((main_label, result["works"]), ("Альтернатива", result["alternatives"])):
        for line in lines:
            writer.writerow([safe(v) for v in (label, line["work_id"], line["name"], line["unit"], line["quantity"],
                                               line["unit_price_rub"], line["amount_rub"], line["reason"], line["note"],
                                               line["source_sheet"], line["source_row"])])
    writer.writerow([])
    label = "Предварительно, руб." if result.get("draft_basis") else "По рассчитанным основным позициям, руб."
    writer.writerow([label, result["subtotal_priced_lines_rub"] or "Не рассчитано"])
    for option in result.get("review_options", []):
        writer.writerow([safe(v) for v in ("Для проверки, вне итога", option["work_id"], option["name"],
                                           option["unit"], "", option["unit_price_rub"], "", option["question"])])
    writer.writerow(["Полный расчёт выбранных работ", "Да" if result["calculation_complete_for_selected_works"] else "Нет"])
    if result["materials"] or result["materials_not_found"]:
        writer.writerow([])
        writer.writerow(["Материалы", "Работа", "Наименование", "Артикул", "Поставщик", "Нужно", "Ед.",
                         "Купить", "Ед. цены", "Цена, руб.", "Сумма, руб.", "Дата цены", "Потребность"])
        for line in result["materials"]:
            writer.writerow([safe(v) for v in ("", line["work_id"], line["name"], line["article"], line["supplier"],
                                               line["need_qty"], line["base_unit"], line["buy_qty"], line["price_unit"],
                                               line["price_rub"], line["amount_rub"], line["price_date"], line["need"])])
        for item in result["materials_not_found"]:
            writer.writerow([safe(v) for v in ("Не подобран", item["work_id"], item["query"], "", "", "", item["unit"],
                                               "", "", "", "", "", item["reason"])])
        writer.writerow(["Материалы итого, руб.", result["materials_total_rub"] or "Не рассчитано"])

    # Техника — необязательный блок (в старых сметах его нет); стоимость — только по тарифу владельца.
    if result.get("equipment_requirements"):
        writer.writerow([])
        writer.writerow(["Техника", "Работа", "Наименование", "Назначение", "Основание", "Стоимость", "Проверить"])
        for item in result["equipment_requirements"]:
            writer.writerow([safe(v) for v in ("", item["work_id"], f"{item['name']} — {item['technical_name']}",
                                               item["purpose"], item["evidence"],
                                               "в расценке" if item["pricing_status"] == "included_in_rate"
                                               else "общий выезд" if item["pricing_status"] == "shared_order"
                                               else (f"{item['amount_rub']} руб. ({item['quantity']} {item['unit']})"
                                                     if item.get("amount_rub") else "не рассчитана"),
                                               "да" if item["needs_human_confirmation"] else "нет")])
    for fid, detail in result.get("finding_details", {}).items():
        if detail.get("access"):
            writer.writerow(["Проверить доступ", safe(fid), detail["access"]["question"]])
    if result.get("materials") or result.get("materials_not_found") or result.get("equipment_requirements"):
        writer.writerow(["Итого с учтённой техникой, руб.", result.get("total_rub") or "Не рассчитано"])
        if result.get("resources_review_total_rub") and Decimal(result["resources_review_total_rub"]):
            writer.writerow(["С учётом предварительных сумм, руб.", result["total_with_review_rub"]])
    return "﻿" + output.getvalue()
