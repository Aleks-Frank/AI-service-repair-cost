"""Разделяем причину обращения и подтверждённую операцию ПЗР."""

import re
from dataclasses import dataclass

from llm.estimator.compatibility import action_of
from llm.estimator.schemas import Finding
from rag.repair_context import HeatEvidence, local_heat_loss
from rag.term_dictionary import stems


@dataclass(frozen=True)
class Review:
    reason: str
    question: str
    # Это гипотезы для осмотра, не дополнительные совпадения по операции.
    titles: str = ""

    def options(self, catalog):
        if not self.titles:
            return []
        return [
            {"work_id": rate.code, "name": rate.name}
            for rate in catalog
            if rate.code not in {"1-282", "1-284", "3-1"} and re.search(self.titles, rate.name, re.IGNORECASE)
        ]


_HEATING = re.compile(
    r"\b(?:батаре|радиатор|отоплен|теплоснабж|теплопотреб|теплоносител|стояк\w* холодн|холодн\w* стояк)"
)
_AIR_DONE = re.compile(
    r"\b(?:воздух\w*\s+(?:(?:уже|также|тоже)\s+)?(?:спустил|спускал|выпустил|стравил|удалил|спущен|сбросил)|"
    r"(?:спустил|спускал|выпустил|стравил|удалил)\w*\s+воздух|развоздушил|развоздушен|"
    r"(?:спуск|удаление) воздуха (?:уже )?(?:выполнен|произведен|проведен))"
)
_AIR_REQUEST = re.compile(
    r"\b(?:(?:спустить|выпустить|стравить|удалить|удаление|спуск|снять|снятие|сбросить|сброс)\s+воздух|развоздушить|развоздушивание)"
)
_PUMP = re.compile(r"\b(?:откачать|откачка|откачку|водоотлив)\b")
_SETUP = re.compile(r"\b(?:подготов|подключ|отключ)\w*\s+(?:дренажн\w+\s+)?насос")
_PRESSURE = re.compile(r"\b(?:напор|скачет давлен|перепад\w* давлен|низк\w* давлен)")
_WATER = re.compile(r"\b(?:вод[ауые]|гвс|хвс|водоснабжен)")
_AUTO = re.compile(r"\b(?:автоматик|автоматическ\w* регулирован|контроллер\w* отопления)")
_LEAK = re.compile(r"\b(?:теч(?:ь|ет|ка)|подтек|протеч|протека|утеч|капа|бежит вод|топит|затоп|сочится)")
_VALVE = re.compile(r"\b(?:редуктор|регулятор\w* давлен|воздухоотводчик|кран|вентиль|арматур|задвижк)")
_PIPE = re.compile(r"\b(?:труб|стояк|гвс|хвс|водопровод|теплоснабж)")
_LIGHT = re.compile(r"\b(?:освещен|светильник|прожектор|лампоч|ламп[ыауе]?\b)")
_WIRING = re.compile(r"\b(?:(?:электро)?проводк|кабел)")
_DOOR = re.compile(r"\bдвер")
_HINGES = re.compile(r"\b(?:петл|петель)")
_WOOD = re.compile(r"\bдеревянн")


def normalized(text):
    return " ".join(text.lower().replace("ё", "е").split())


def refocus_flood(finding: Finding, source: str) -> Finding:
    """Единственный объект на фото подменил описанное затопление. Не утверждаем поломку по фото."""
    text = normalized(source)
    if not (
        re.search(r"\b(?:топит|затоп|подтоп)", text)
        and "насос" in text
        and not re.search(
            r"решетк|люк|крышк|замен|демонт|установ|без откач|не (?:нужно |надо )?откач|"
            r"не (?:затоп|подтоп|топит)|затоплени[яе] нет|откач\w+ (?:не |уже )",
            text,
        )
        and re.search(r"решетк|люк", normalized(finding.object_name))
        and not re.search(
            r"сломан|разбит|трещин|провал|отсутств|поврежден", normalized(finding.visible_issue)
        )
    ):
        return finding
    return Finding(
        finding_id=finding.finding_id,
        object_name="Затопленный участок и насосы",
        visible_issue=source[:700],
        image_numbers=finding.image_numbers,
        search_queries=["водоотлив насосами", "подключение дренажного насоса"],
        operation="Водоотлив насосами",
        operation_status="unknown",
    )


def metal_door_paint(text: str, obj: str, symptom: str) -> str | None:
    """Отличаем перекраску металла от общей расценки для дверных блоков."""
    source = normalized(text)
    visible = normalized(f"{source} {symptom}")
    if (
        re.search(r"\b(?:покрас|окрас|перекрас)", source)
        and "двер" in source
        and "двер" in normalized(obj)
        and not re.search(
            r"дерев|пластик|стекл|пвх|рам|ручк|петл|замок|замк|порошков|водоэмульс|"
            r"акрил|участок|частичн|точечн|\b(?:не|без|или|кроме)\b",
            visible,
        )
        and re.search(r"металлич|стальн|железн|ржав|коррози", visible)
        and re.search(r"стар\w+ (?:сло\w+ )?(?:краск|покрыт|эмал)|ранее окраш|перекрас|облез", visible)
    ):
        return r"^окраска масляными составами ранее окрашенных больших металлических поверхностей \(двери\)"
    return None


def towel_venting(source: str) -> bool:
    """Признак удаления воздуха у водяного прибора. Холодного прибора самого по себе недостаточно."""
    text = normalized(source)
    return bool("полотенцесуш" in text
        and not re.search(r"электр|тэн\b|проводк|замен|демонт|протеч|течет|капа|не завоздуш|нет воздух", text)
        and (_AIR_REQUEST.search(text) or re.search(r"завоздуш|воздушн\w* пробк", text))
        and not unsupported_procedure(text, "Удаление воздуха из системы теплоснабжения"))


def heating_issue(text: str) -> bool:
    return bool(
        _HEATING.search(text)
        and re.search(
            r"холод|не\s+(?:гре|прогрева|работа|отаплива)|нет\b|отсутств|еле тепл|выключа|неисправ|провер|"
            r"\b(?:пропал[оаи]?|исчезл[оаи]?|перестал[оаи]? (?:греть|работать))\b",
            text,
        )
    )


def explicit_title(source: str) -> str | None:
    """Узкое условие отбора по названию только из заявки или осмотра."""
    text = normalized(source)
    if (
        re.search(r"\b(?:не|без|или|кроме|выполнен\w*|произведен\w*|завершен\w*)\b", text)
        or len(
            re.findall(
                r"\b(?:замен|установ|прочист|отрегулир|регулиров|перепрограмм|спуст|удал|откач|ревизи|развоздуш)",
                text,
            )
        )
        > 1
    ):
        return None
    if re.search(r"\bдренажн\w* насос(?:а|ы|ов)?\b", text) and not re.search(
        r"замен|поменя|ремонт|подключ|перенос|откач|вместо|с последующ|уже|выполнили", text
    ):
        target = r" (?:\d+ |два |три |четыре )?(?:нов\w* |стар\w* )?дренажн\w* насос(?:а|ы|ов)?\b"
        install = re.search(r"\b(?:установить|установка|смонтировать|монтаж)" + target, text)
        remove = re.search(r"\b(?:демонтировать|демонтаж|снять|снятие)" + target, text)
        if bool(install) != bool(remove) and not re.search(
            r"\b(?:демонтаж|снять|демонтир)" if install else r"\b(?:установ|смонтир|монтаж)", text
        ):
            return (r"^установка \(перенос\) дренажных насосов" if install
                    else r"^демонтаж дренажных насосов")
    if (re.search(r"\b(?:модернизировать|модернизация|переделать|переоборудовать)\b", text)
            and re.search(r"люминесцентн\w* светильник", text)
            and re.search(r"(?:под|на) (?:светодиодн\w*|led)\b", text)
            and not re.search(r"замен|демонт|снять|уже", text)):
        return r"^модернизация люминесцентного светильника под светодиодные лампы"
    if ("доводчик" in text and not re.search(r"рычаг|тяг[аи]|замен|демонт|снять|установ", text)
            and re.search(r"отремонт|ремонт|регулир|почини", text)):
        return r"^ремонт, регулировка доводчика"
    if (_HEATING.search(text) and re.search(r"\b(?:запуск|запустить)\s+(?:систем\w* )?отоплен", text)
            and not re.search(r"квартир|стояк|радиатор|батаре|комнат|после запуска", text)):
        return r"^запуск системы отопления в мкд"
    if re.search(r"опломбир|установ\w* пломб", text) and re.search(r"счетчик|прибор\w* учета", text):
        return r"^опломбирование приборов учета"
    if "датчик" in text and "движен" in text and action_of(text) == "installation":
        return r"^установка датчиков движения"
    if _DOOR.search(text) and re.search(r"\b(?:отрегулир|регулиров)", text):
        if _WOOD.search(text) and _HINGES.search(text):
            return r"^регулировка петель на дверях деревянных"
        if "доводчик" in text and not _HINGES.search(text):
            return r"^ремонт, регулировка доводчика"
    if _HEATING.search(text) and _AIR_REQUEST.search(text) and not _AIR_DONE.search(text):
        return r"^удаление воздуха из системы теплоснабжения"
    if _PUMP.search(text) and _WATER.search(text) and "насос" in text and not _SETUP.search(text):
        return r"^водоотлив насосами\.?$"
    if re.search(r"\bревизи[яю] регулятор\w* перепада давления", text) and (
        _WATER.search(text) or _HEATING.search(text)
    ):
        return r"^ревизия регуляторов перепада давления"
    if action_of(text) == "reprogramming" and "освещен" in text and re.search(r"уличн|наружн|дворов", text):
        return r"^перепрограммирование таймера времени уличного"
    return None


def lighting_conversion(source, support):
    """Различаем заявленную операцию, признаки перехода на LED и гипотезу по аналогам."""
    text = normalized(source)
    if not re.search(r"ламп|светильник", text) or re.search(
        r"наружн|уличн|накаливан|только|без (?:передел|модерн|переоборуд)|"
        r"не (?:замен|меня|передел|модерн|переоборуд)|не в ламп|патрон|проводк|"
        r"\b(?:[еe]\s*(?:14|27|40)|g[uхx]?\s*(?:5|9|10|53))\b", text
    ):
        return None
    if re.search(r"уже|не требуется|не нужно|не надо|выполнен|сделан|не переводи|без замен", text):
        return None
    if (re.search(r"переоборудовать|перевести|переделать|модернизир|модернизац", text)
            and re.search(r"светодиод|led", text)):
        return "explicit"
    if re.search(r"замен\w* светильник|цел(?:иком|ый)", text):
        return None
    if (re.search(r"люминесцент|эпра|эмпра|дроссел", text)
            and re.search(r"\b(?:под|на) (?:светодиод|led)", text)
            and re.search(r"замен|смен|убрать|снять|отключить|демонт", text)):
        return "technology"
    hits = support.get("2-228", 0)
    if hits >= 3 and hits > sum(support.get(c, 0) for c in ("2-218", "2-219", "2-220", "2-224", "2-227")):
        return "history"
    if (hits >= 2 and re.search(r"лестниц|холл|коридор|тамбур|паркинг", text)
            and re.search(r"не гор|не работа|перегор|не свет", text)
            and not re.search(r"заменить|поменять|трубк|цокол", text)):
        return "possible"
    return None


def decision_hint(source: str) -> str | None:
    """Указания только по первичному тексту. Гипотеза наблюдения не служит подтверждением."""
    text = normalized(source)
    if "уплотнител" in text and "двер" in text:
        return ("Различай смену старого дверного уплотнителя и утепление двери самоклеящейся лентой. "
                "Сравни материал и условия расценки. Число этажей не задаёт метраж.")
    if "ручк" in text and "двер" in text:
        return ("Подбирай дверную ручку к типу двери. Для скобы или дуги ищи специальную расценку. "
                "Замок и доводчик требуют собственного основания.")
    if (
        "восстанов" in text
        and "освещен" in text
        and not re.search(r"щит|линия|провод|автомат|датчик|таймер|не в ламп|не замен|без замен", text)
    ):
        return (
            "Для плановой калькуляции сопоставь смену отдельных ламп и замену светильников целиком. "
            "Смена лампы в закрытом светильнике означает замену лампы с сохранением корпуса. "
            "Если тип неизвестен, выбери наиболее вероятный совместимый вариант с учётом истории, "
            "укажи допущение. Не считай число этажей количеством изделий."
        )
    if _HEATING.search(text) and (_AIR_REQUEST.search(text) or _AIR_DONE.search(text) or heating_issue(text)):
        return (
            "Спуск, снятие, стравливание и удаление воздуха из системы отопления обозначают одну операцию. "
            "Уже выполненную или запрещённую операцию не повторяй. Для холодного стояка или комнаты "
            "допускается плановое удаление воздуха как гипотеза по аналогам. Если причина неизвестна, "
            "укажи допущение и выбери одну наиболее вероятную совместимую работу в works. "
            "Не расширяй локальную заявку до запуска всего дома."
        )
    if _WATER.search(text) and _PRESSURE.search(text):
        return "Жалоба на напор воды. Отличай ревизию регулятора перепада давления от очистки фильтра. Для плана выбери один вероятный вариант и укажи предполагаемый узел в assumptions."
    if _PUMP.search(text) or ("насос" in text and _LEAK.search(text)):
        return (
            "Откачка воды насосами означает водоотлив. Подготовка и подключение насосов отличаются от самой откачки. "
            "При затоплении и остановке насосов сравни эти варианты для плана. Не добавляй замену "
            "предметов, рядом с которыми видна вода, без признаков их повреждения."
        )
    return None


def prioritized_review(review: Review, source: str, catalog, evidence: HeatEvidence | None, limit: int):
    """Ранжируем только варианты для инженера. Сумма не начисляется."""
    options = review.options(catalog)
    result = {"reason": review.reason, "question": review.question, "options": options[:limit]}
    if not (
        review.reason == "heating_diagnosis" and evidence and evidence.recommend and local_heat_loss(source)
    ):
        return result
    rate = next(
        (
            r
            for r in catalog
            if r.code == "2-190"
            and r.unit == "стояк"
            and r.unit_price
            and r.unit_price > 0
            and normalized(r.name).startswith("удаление воздуха из системы теплоснабжения")
        ),
        None,
    )
    if rate is None:
        return result
    result["check_first"] = {
        "work_id": rate.code,
        "name": rate.name,
        "unit": rate.unit,
        "unit_price_rub": str(rate.unit_price),
        "supporting_groups": evidence.supporting,
        "groups": evidence.groups,
        "charged": False,
    }
    result["question"] = (
        f"Проверьте, есть ли воздушная пробка и требуется ли спуск воздуха (ПЗР {rate.code}). "
        f"Уточните число стояков. В истории эту работу указывали в {evidence.supporting} из {evidence.groups} "
        "групп обращений с локальным отсутствием тепла."
    )
    result["options"] = sorted(options, key=lambda x: x["work_id"] != rate.code)[:limit]
    return result


def unsupported_procedure(source: str, title: str) -> str | None:
    """Прямые противоречия и неподтверждённый переход от симптома к платной работе."""
    text = normalized(source)
    name = normalized(title)
    if name.startswith("водоотлив насосами"):
        if not (_PUMP.search(text) or _SETUP.search(text)) or re.search(
            r"\b(?:не (?:надо |нужно )?откач|без откач|откач\w+ (?:не |уже )|водоотлив не )", text
        ):
            return "Не подтверждена необходимость водоотлива или подключения насосов."
        if "подготовка" in name and not _SETUP.search(text):
            return "Подключение насосов как отдельная операция не заявлено."
        if "подготовка" not in name and not _PUMP.search(text):
            return "Для подключения насоса отдельно не подтверждена откачка воды."
    if _PRESSURE.search(text) and _WATER.search(text) and not re.search(r"\b(?:отоплен|теплоснабж)", text):
        if re.search(r"системы (?:теплоснабжения|отопления)", name):
            return "Жалоба на давление воды не подтверждает работы на отоплении."
        if name.startswith("ревизия регуляторов перепада давления") and "регулятор" not in text:
            return "Нужно подтвердить неисправность регулятора перепада давления."
    if name.startswith("удаление воздуха из системы теплоснабжения"):
        if re.search(
            r"\b(?:не (?:надо |нужно )?(?:спускать|спустить|удалять|удалить|стравливать|стравить|снять|сбросить) воздух|"
            r"без спуска воздуха|(?:спуск|удаление|снятие|сброс) воздуха не (?:требуется|нуж|надо)|"
            r"(?:не (?:надо |нужно )?развоздуш|развоздушивание не (?:требуется|нуж)))",
            text,
        ):
            return "Спуск воздуха исключён в заявке."
        if _AIR_DONE.search(text) and not re.search(
            r"\b(?:спустить|выпустить|стравить|удалить|снять|сбросить) воздух|развоздушить\b", text
        ):
            return "Воздух уже спускали. Повторная операция не запрошена."
        if _AIR_REQUEST.search(text):
            return None
        if heating_issue(text) and not re.search(r"воздушн\w+ пробк|завоздуш", text):
            return "По отсутствию отопления нельзя установить наличие воздуха в стояке."
    if name.startswith(
        "пуско-наладочные работы на системе автоматического регулирования теплопотребления"
    ) and not _AUTO.search(text):
        return "Не подтверждена наладка общедомовой автоматики."
    if name.startswith("регулировка петель на дверях деревянных") and (
        not _WOOD.search(text) or not _HINGES.search(text)
    ):
        return "Проверьте материал двери и необходимость регулировки именно петель."
    if "водоразборных и туалетных" in name and re.search(
        r"шаров|запорн|перекрыти|коллектор|редуктор|отоплен", text
    ):
        return "Водоразборный кран и запорная арматура имеют разное назначение."
    if name.startswith("прокладка провода") and _WIRING.search(text):
        if "кабель-канале" in name:
            route = r"кабель[- ]?канал|гофр"
        elif "в трубе" in name:
            route = r"\bтруб"
        elif "провододержател" in name:
            route = r"провододержател"
        else:
            return None
        if not re.search(route, text):
            return "Не подтверждён способ прокладки провода."
    return None


def unresolved_scope(finding: Finding, source: str, *, shared_description: str = "") -> Review | None:
    """Если точной расценки не найдено, выясняем, определено ли само задание."""
    text = normalized(source)
    own = normalized(f"{finding.object_name} {finding.visible_issue} {finding.operation}")
    context = text or own
    if _AIR_DONE.search(context) and not _AIR_REQUEST.search(context):
        return Review(
            "venting_done",
            "После спуска воздуха подтвердите причину неисправности и необходимость повторной работы.",
        )
    if _WATER.search(context) and _PRESSURE.search(context) and not _LEAK.search(context):
        return Review(
            "water_pressure",
            "Уточните, какой узел неисправен и где он установлен. Требуется ревизия регулятора перепада давления или очистка фильтра?",
            r"^ревизия регуляторов перепада давления|^очистка (?:вводных )?фильтров грубой очистки",
        )
    if "редуктор" in context and "ревизи" in context:
        return Review(
            "regulator_type",
            "Уточните, является ли редуктор регулятором перепада давления и нужна ли ревизия или замена.",
            r"^ревизия регуляторов перепада давления",
        )
    if heating_issue(context) and not _AIR_REQUEST.search(context):
        return Review(
            "heating_diagnosis",
            "Уточните причину отсутствия тепла, участок и число затронутых стояков. Нужна ли работа с общедомовой автоматикой?",
            r"^удаление воздуха из системы теплоснабжения|^пуско-наладочные работы на системе автоматического регулирования теплопотребления",
        )
    if _WIRING.search(context) and re.search(r"замен|пролож|прокладк|поменя", context):
        return Review(
            "cable_route",
            "Уточните способ прокладки, длину кабеля и требуется ли демонтаж старой проводки.",
            r"^прокладка провода\b",
        )
    if re.search(r"из гвс.*холодн|из (?:горячего )?крана.*холодн|вместо горячей", context):
        return Review(
            "water_temperature", "Уточните причину низкой температуры ГВС и узел, требующий ремонта."
        )
    if _LEAK.search(context):
        if "канализац" in context:
            return Review(
                "sewer_diagnosis",
                "Уточните причину течи. Если подтверждён засор, укажите, где он находится — внутри здания или во дворе, диаметр и длину участка.",
                r"^очистка канализационной сети",
            )
        if "насос" in context:
            return Review(
                "pump_diagnosis",
                "Требуется откачка воды или ремонт насоса? Уточните место, состав и объём работ.",
                r"^водоотлив насосами",
            )
        if _VALVE.search(context):
            title = ""
            if "редуктор" in context or "регулятор" in context:
                title = r"^ревизия регуляторов перепада давления"
            return Review(
                "valve_diagnosis",
                "Уточните источник течи и требуется ли ревизия, ремонт соединения или замена изделия. Для замены нужны тип соединения и Ду.",
                title,
            )
        if _PIPE.search(context):
            return Review(
                "pipe_diagnosis",
                "Уточните место течи, вид повреждения, диаметр и способ ремонта трубы.",
                r"^(?:временная )?заделка свищей и трещин на внутренних трубопроводах",
            )
        return Review(
            "leak_diagnosis", "Уточните источник протечки, зону ответственности и необходимую операцию."
        )
    if _VALVE.search(context) and re.search(r"свист|шумит|гудит|закрыт|шаров|запорн", context):
        return Review(
            "valve_diagnosis",
            "Уточните назначение арматуры и операцию. Для замены укажите тип соединения и Ду.",
        )
    if _LIGHT.search(context) and re.search(r"таймер|график|включенн|датчик|не выключа", context + " " + own):
        outdoors = bool(re.search(r"наружн|уличн|дворов", context) and finding.environment != "indoor")
        return Review(
            "lighting_control",
            "Уточните, нужно ли изменить график таймера или устранить неисправность датчика либо проводки.",
            r"^перепрограммирование таймера" if outdoors else "",
        )
    if _LIGHT.search(context) and re.search(r"восстанов|тускл|неисправн\w* освещен", context):
        return Review(
            "lighting_scope",
            "Что неисправно — лампы, светильники целиком или линия питания? Уточните тип и число изделий.",
            r"^(?:замена ламп накаливания|смена ламп:|смена светильников:)"
            if finding.environment == "indoor"
            else "",
        )
    if _DOOR.search(context) and re.search(r"петл|петель|закрыва|регулир|доводчик", context):
        return Review(
            "door_scope",
            "Уточните материал двери и что нужно регулировать — петли, доводчик или дверь целиком.",
            r"^регулировка петель на дверях|^комплексная регулировка двери|^ремонт, регулировка доводчика",
        )
    if re.search(r"\b(?:осмотр|диагност|провер\w* причин|выяснит|определени\w* причин)", own):
        return Review("diagnosis_only", "Какая неисправность и конкретная операция подтверждены при осмотре?")
    if re.search(r"\b(?:терморегулятор|термоголовк)", context):
        return Review(
            "thermostat", "Уточните тип регулятора и состав работ. Требуется ли замена самого радиатора?"
        )
    if (
        shared_description
        and finding.operation_status == "inferred"
        and stems(finding.object_name).isdisjoint(stems(shared_description))
    ):
        return Review(
            "unconfirmed_object", "Подтвердите, что для объекта на фото требуется отдельная работа."
        )
    return None
