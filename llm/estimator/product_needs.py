"""Штучное изделие при замене или установке. Расходники имеют собственные нормы."""

import re

from llm.estimator.compatibility import action_of
from llm.estimator.material_history import PRODUCTS
from llm.estimator.quantities import product, work_product
from llm.estimator.replacement import _fits, nominal_diameter

# Только работы, где единица расценки соответствует одному устанавливаемому изделию.
_NAMES = {
    "fixture": "светильник",
    "lamp": "лампа",
    "sink": "раковина",
    "valve": "арматура",
    "switch": "выключатель",
    "socket": "розетка",
}
_VALVE_TYPES = {
    "кран шаровый": r"\bшаров\w*\b",
    "вентиль": r"\bвентил(?:ь|я|и|ей)\b",
    "задвижка": r"\bзадвиж",
    "клапан обратный": r"\b(?:обратн\w* клапан|клапан\w* обратн)",
}
_CONNECTIONS = {
    "муфтовый": r"\b(?:муфтов|резьбов|[вн]р\b|внутр\.|наруж\.)",
    "фланцевый": r"\bфланцев",
}
_ACCESSORY = re.compile(
    r"\b(?:креп[её]ж|кронштейн|дюбел|патрон|плафон|драйвер|прокладк|сифон|кабель|провод|"
    r"линз|рассеивател|уплотнит|стартер|корпус|блок питан|держател|комплектующ|эпра|эмпра|балласт|дроссел|пускорегулир)",
    re.IGNORECASE,
)
_SPECS = {
    "цоколь": re.compile(
        r"(?<![а-яa-z0-9])(?:[еe]\s*(?:14|27|40)|g(?:u|x)?[ -]*(?:5\.3|53|10|13|9|5))(?!\w)", re.IGNORECASE
    ),
    "мощность": re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:вт|w)\b", re.IGNORECASE),
    "типоразмер": re.compile(r"(?<![а-яa-z0-9])[тt]\s*(5|8|12)(?!\d)", re.IGNORECASE),
}


def lamp_search_query(need: dict) -> str:
    """Расширение только для поиска по прайсу. Не выдаём примеры из ПЗР за данные осмотра."""
    query = need["query"]
    if (
        need.get("product") == "lamp"
        and need.get("work_id") in {"2-221", "2-245"}
        and re.fullmatch(r"(?:лампа уличная|уличная лампа|лампа)", query, re.IGNORECASE)
    ):
        return "лампа светодиодная для наружного освещения"
    if not need.get("linear_lamp"):
        return query
    return query if "линейн" in query.lower() else query + " линейная"


def _specs(text: str, kind: str) -> dict[str, set[str]]:
    if kind == "valve":
        diameter = nominal_diameter(text, marked_only=True)
        return {
            "Ду": {str(diameter)} if diameter else set(),
            "тип": {k for k, pattern in _VALVE_TYPES.items() if re.search(pattern, text, re.IGNORECASE)},
            "соединение": {k for k, pattern in _CONNECTIONS.items() if re.search(pattern, text, re.IGNORECASE)},
        }
    result = {
        key: {
            re.sub(r"\s+", "", v.lower()).replace("-", "").replace("е", "e").replace(",", ".")
            for v in pattern.findall(text)
        }
        for key, pattern in _SPECS.items()
        if key == "мощность" or kind == "lamp"
    }
    if kind == "lamp":
        result["технология"] = {
            name
            for name, pattern in (("светодиодная", r"светодиод|\bled\b"), ("люминесцентная", r"люминесцент"))
            if re.search(pattern, text, re.IGNORECASE)
        }
    return result


def product_conflict(need: dict, name: str, unit: str) -> str | None:
    kind = need.get("product")
    if not kind:
        return None
    if kind == "door_seal":
        if unit != "м" or not re.search(r"уплотнител|уплотнительная резина", name, re.IGNORECASE):
            return "нужен дверной уплотнитель с ценой за метр"
        if re.search(r"труб|сантех|резьб|холодильник|автомобил", name, re.IGNORECASE):
            return "уплотнитель другого назначения"
        if need["work_id"] == "1-83" and not re.search(r"\b20\s*мм\b", name, re.IGNORECASE):
            return "не подтверждена толщина 20 мм"
        return None
    if kind == "wire":
        if unit != "м" or not re.match(
            r"^провод\s+(?:установочн|пу[г]?в\b|пв[- ]?[13]\b)", name.strip(), re.IGNORECASE
        ):
            return "не подтверждён установочный провод с ценой за метр"
        return None
    if kind == "terminal" and not re.match(
        r"^(?:клеммник|клемма|зажим соединительный)\b", name.strip(), re.IGNORECASE
    ):
        return "не подтверждён вид клеммника"
    if kind == "terminal" and unit == "шт":
        return None
    if unit != "шт":
        return "нужна цена в пересчёте на штуки"
    if kind in {"door_stop", "door_handle", "window_handle"}:
        target = r"ограничител|стопор|упор|фиксатор" if kind == "door_stop" else r"ручк"
        domain, other = (r"окн|окон", r"двер") if kind == "window_handle" else (r"двер", r"окн|окон")
        if (
            not re.search(target, name, re.IGNORECASE)
            or not re.search(domain, name, re.IGNORECASE)
            or re.search(other, name, re.IGNORECASE)
        ):
            return "не подтверждено назначение фурнитуры"
        if need["work_id"] == "1-295" and not re.search(r"скоб|дуг", name, re.IGNORECASE):
            return "нужна ручка-скоба или дуга"
        if re.search(r"^(?:накладк|винт|крепеж|крепёж|комплект креп)", name, re.IGNORECASE):
            return "крепёж вместо изделия"
        return None
    if kind == "cartridge":
        if not re.search(r"картридж|элемент фильтр|фильтрующ\w+ элемент", name, re.IGNORECASE) or re.search(
            r"смесител|принтер|кран|корпус для|кувшин|чернил", name, re.IGNORECASE
        ):
            return "нужен сменный фильтрующий элемент для воды"
        return None
    if kind == "planned_valve":
        target = need["valve_target"]
        if not re.search(target, name, re.IGNORECASE) or _ACCESSORY.search(name.split(" для ")[0]):
            return "другое изделие вместо запорной арматуры"
        diameter = nominal_diameter(name, marked_only=True)
        if not diameter or not _fits(need["work_name"], diameter):
            return "Ду изделия не подтверждён в диапазоне расценки"
        if need.get("valve_dn") and diameter != need["valve_dn"]:
            return "диаметр не совпадает с заявкой"
        if re.search(r"фланцев|под привар|сварн", name, re.IGNORECASE):
            return "не подходит для муфтовой арматуры"
        return None
    special = r"бактерицид|ультрафиолет|фитоламп|для растений"
    if kind == "lamp" and re.search(special, name, re.IGNORECASE) and not re.search(
        special, need["query"], re.IGNORECASE
    ):
        return "специальная лампа вместо общего освещения"
    if kind == "lamp" and need.get("work_id") in {"2-221", "2-245"}:
        if re.search(r"только для помещений|для внутреннего освещения", name, re.IGNORECASE):
            return "лампа для внутреннего освещения"
        if re.search(r"\b(?:gu5[.,]3|gu10|g9|g4)\b", name, re.IGNORECASE) and not need.get(
            "required_specs", {}
        ).get("цоколь"):
            return "для наружного освещения не подтверждён специальный цоколь"
    if kind == "lamp" and re.search(
        r"\b(?:(?:электро|свето)?гирлянд|(?:электро)?фигур|столб|опор[аыуе]\b|боллард|фонар|прожектор|светильник)",
        re.split(r"\bламп", name, maxsplit=1, flags=re.IGNORECASE)[0],
        re.IGNORECASE,
    ):
        return "другое изделие с лампами вместо отдельной лампы"
    if kind in PRODUCTS:
        # Историческая подсказка о стартере не разрешает покупку лампы или патрона для него.
        if not re.match(PRODUCTS[kind][0], name.strip(), re.IGNORECASE):
            return "не подтверждён вид изделия из истории"
        return None
    if _ACCESSORY.search(name.split(" для ")[0]) and not re.match(
        r"^(?:ламп|светильник|прожектор|раковин|умывальник)", name, re.IGNORECASE
    ):
        return "комплектующая вместо изделия"
    if product(name) != kind:
        return "не подтверждён вид изделия"
    required = need.get("required_specs", {})
    if kind == "valve" and not {"Ду", "тип", "соединение"}.issubset(required):
        return "нужно уточнить тип арматуры, соединение и Ду"
    actual = _specs(name, kind)
    if need.get("linear_lamp") and (
        not (actual.get("типоразмер") or actual.get("цоколь", set()) & {"g5", "g13"})
        or actual.get("цоколь", set()) - {"g5", "g13"}
    ):
        return "для 2-220 нужна линейная лампа соответствующего типоразмера"
    for key, expected in required.items():
        if actual.get(key) != {expected}:
            return f"не подтверждено требование ({key})"
    return None


def _main_product(line, source):
    """Расценки с известной потребностью на единицу работы."""
    code = line["work_id"]
    title = line["name"].lower()
    if line["unit"] == "м" and code in {"1-82", "1-83"} and "двер" in title:
        if code == "1-82" and "самоклеющ" in title:
            return "door_seal", "уплотнитель дверной самоклеящийся", r"уплотнител|лент"
        if code == "1-83" and "резины" in title and "20 мм" in title:
            return "door_seal", "уплотнитель резиновый дверной 20 мм", r"уплотнител|резин"
    if line["unit"] != "шт":
        return None
    if code == "1-56" and "ограничителя для двери" in title:
        # Формулировка прайсов. Слово «открывания» смещает выдачу к оконной фурнитуре.
        return "door_stop", "ограничитель для двери", r"ограничител|стопор|фиксатор|упор"
    if code == "1-295" and "дверной ручки" in title:
        return "door_handle", "ручка скоба дверная", r"ручк"
    if code == "1-294" and "установка ручки" in title:
        door = bool(re.search(r"двер", source, re.IGNORECASE))
        window = bool(re.search(r"окн|окон", source, re.IGNORECASE))
        if door != window:
            return (
                ("door_handle", "ручка дверная", r"ручк") if door else ("window_handle", "ручка оконная", r"ручк")
            )
    if code == "2-197" and "фильтрующих элементов" in title:
        return "cartridge", "картридж для фильтра воды", r"картридж|фильтр|элемент фильтрации"
    return None


def normalize_products(needs: list[dict], works: list[dict], source: str) -> list[dict]:
    """После объединения источников оставляем одно основное изделие на единицу работы."""
    changes = []
    next_id = 1 + max((int(n["need_id"][1:]) for n in needs if re.fullmatch(r"m\d+", n["need_id"])), default=0)
    for line in works:
        if main := _main_product(line, source):
            kind, query, pattern = main
            own = [
                n
                for n in needs
                if n["work_id"] == line["work_id"]
                and n["finding_id"] == line["finding_id"]
                and re.search(pattern, n["query"], re.IGNORECASE)
                and not re.search(r"креп[её]ж|винт|саморез|прокладк", n["query"], re.IGNORECASE)
            ]
            if not own:
                own = [
                    {
                        "need_id": f"m{next_id}",
                        "finding_id": line["finding_id"],
                        "work_id": line["work_id"],
                        "work_name": line["name"],
                        "work_unit": line["unit"],
                        "work_quantity": line["quantity"],
                        "query": query,
                        "reason": "основное изделие по расценке",
                    }
                ]
                needs.extend(own)
                next_id += 1
                changes.append({"added": own[0]["need_id"]})
            for extra in own[1:]:
                needs.remove(extra)
                changes.append({"duplicate": extra["query"], "kept": own[0]["need_id"]})
            need = own[0]
            need.update(product=kind, unit=line["unit"], qty_per_work_unit="1", consumable=False)
            if not re.search(r"\d", need["query"]) and (kind != "door_seal" or line["work_id"] == "1-83"):
                need["query"] = query
            continue
        if line["work_id"] == "2-228" and line["unit"] == "лампа" and "модернизац" in line["name"].lower():
            lamps = [
                n
                for n in needs
                if n["work_id"] == "2-228"
                and n["finding_id"] == line["finding_id"]
                and product(n["query"]) == "lamp"
                and not _ACCESSORY.search(n["query"].split(" для ")[0])
            ]
            if not lamps:
                lamps = [
                    {
                        "need_id": f"m{next_id}",
                        "finding_id": line["finding_id"],
                        "work_id": line["work_id"],
                        "work_name": line["name"],
                        "work_unit": line["unit"],
                        "work_quantity": line["quantity"],
                        "query": "лампа светодиодная линейная",
                        "reason": "лампа по составу модернизации",
                    }
                ]
                needs.extend(lamps)
                changes.append({"added": lamps[0]["need_id"]})
                next_id += 1
            need = lamps[0]
            for duplicate in lamps[1:]:
                needs.remove(duplicate)
                changes.append({"duplicate": duplicate["query"], "kept": need["need_id"]})
            specs = {k: next(iter(v)) for k, v in _specs(source, "lamp").items() if len(v) == 1}
            specs["технология"] = "светодиодная"
            need.update(
                product="lamp",
                linear_lamp=True,
                qty_per_work_unit="1",
                consumable=False,
                unit="шт",
                required_specs=specs,
            )
            if need["query"] == "лампа" or "люминесцент" in need["query"].lower():
                need["query"] = "лампа светодиодная линейная"
            changes.append({"need_id": need["need_id"], "basis": "одна лампа на единицу модернизации"})
            continue
        kind = work_product(line["name"], source)
        if (
            kind not in _NAMES
            or line["unit"] != "шт"
            or action_of(line["name"]) not in {"replacement", "installation"}
        ):
            continue
        if kind == "valve" and not re.search(r"(?:муфтов|фланцев)\w* арматур", line["name"], re.IGNORECASE):
            continue
        key = line["finding_id"], line["work_id"]
        if kind in {"switch", "socket"}:
            if not ("выключателей" in line["name"].lower() and "розеток" in line["name"].lower()):
                continue
            for n in needs.copy():
                if (n["finding_id"], n["work_id"]) == key and product(n["query"]) in {"switch", "socket"} - {kind}:
                    changes.append({"other_product": n["query"], "need_id": n["need_id"]})
                    needs.remove(n)
        own = [
            n
            for n in needs
            if (n["finding_id"], n["work_id"]) == key
            and product(n["query"]) == kind
            and not _ACCESSORY.search(n["query"].split(" для ")[0])
        ]
        if not own:
            need = {
                "need_id": f"m{next_id}",
                "finding_id": key[0],
                "work_id": key[1],
                "work_name": line["name"],
                "work_unit": line["unit"],
                "work_quantity": line["quantity"],
                "query": _NAMES[kind],
                "qty_per_work_unit": "1",
                "unit": "шт",
                "consumable": False,
                "reason": "основное изделие по расценке",
            }
            needs.append(need)
            next_id += 1
            own.append(need)
            changes.append({"added": need["need_id"]})
        need = own[0]
        for extra in own[1:]:
            changes.append({"duplicate": extra["query"], "kept": need["need_id"]})
            needs.remove(extra)
        if float(need["qty_per_work_unit"]) != 1 or need["unit"] != "шт" or need["consumable"]:
            changes.append(
                {
                    "need_id": need["need_id"],
                    "previous_rate": need["qty_per_work_unit"],
                    "previous_unit": need["unit"],
                }
            )
        need.update(product=kind, qty_per_work_unit="1", unit="шт", consumable=False)
        if kind == "lamp" and line["work_id"] == "2-220":
            need["linear_lamp"] = True
        if kind == "valve":
            specs = {k: next(iter(v)) for k, v in _specs(source, kind).items() if len(v) == 1}
            diameter = nominal_diameter(source)
            if diameter:
                specs["Ду"] = str(diameter)
            need["required_specs"] = specs
            need["query"] = " ".join(
                filter(
                    None,
                    (
                        specs.get("тип", "арматура"),
                        specs.get("соединение"),
                        f"Ду{diameter}" if diameter else "",
                    ),
                )
            )
            if (
                line.get("provisional")
                and "муфтов" in line["name"].lower()
                and not {"Ду", "тип", "соединение"}.issubset(specs)
            ):
                variants = [
                    (r"воздухоотводчик|клапан сброса воздуха", "воздухоотводчик", r"^воздухоотводчик"),
                    (r"редуктор", "редуктор давления воды", r"^(?:регулятор|редуктор) давления"),
                    (r"\bкран", "кран шаровой муфтовый", r"^кран шаров"),
                ]
                for pattern, query, target in variants:
                    if re.search(pattern, source, re.IGNORECASE):
                        need.update(
                            product="planned_valve",
                            valve_target=target,
                            valve_dn=diameter,
                            query=query + (f" Ду{diameter}" if diameter else ""),
                            planning_assumption="Плановое изделие в диапазоне Ду расценки. " + query,
                        )
                        break
        if kind in {"lamp", "fixture"} and product(source) == kind:
            specs = {k: next(iter(v)) for k, v in _specs(source, kind).items() if len(v) == 1}
            if specs:
                # Только явно заданные параметры. Название расценки может перечислять несколько цоколей.
                need["required_specs"] = specs
                existing = _specs(need["query"], kind)
                for k, v in specs.items():
                    if v not in existing[k]:
                        need["query"] += (
                            " "
                            + {
                                "цоколь": v.upper(),
                                "мощность": v + " Вт",
                                "типоразмер": "T" + v,
                                "технология": v,
                            }[k]
                        )
    return changes
