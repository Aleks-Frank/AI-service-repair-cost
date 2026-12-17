"""Плановый вариант по симптому и аналогам. Не является ни актом, ни диагнозом."""

import re
from decimal import Decimal

from llm.estimator.compatibility import (
    action_of,
    excluded_lamp_change,
    work_conflicts,
    work_object,
)
from llm.estimator.replacement import nominal_diameter, valve_review_pairs
from llm.estimator.scope_review import (
    heating_issue,
    metal_door_paint,
    normalized,
    towel_venting,
    unsupported_procedure,
)
from rag.history import EXCLUDED_CODES
from rag.repair_context import local_heat_loss, unrelated_history
from rag.term_dictionary import stems


def has_repair(result):
    return any(
        w["work_id"] not in EXCLUDED_CODES and Decimal(w.get("amount_rub") or 0) > 0
        for w in result.get("works", ())
    )


# Условия для прогноза при недостатке сведений. Фильтруем по названию и единице
# текущего ПЗР. Ограничения из обращения сильнее статистики по соседям.
def _families(text, details):
    objects = " ".join(normalized(d.get("object", "")) for d in details.values())
    if len(details) == 1:
        detail = next(iter(details.values()))
        if pattern := metal_door_paint(text, objects, detail.get("symptom", "")):
            yield (
                "м2",
                [pattern],
                "Перекраска металлической двери со следами старого покрытия",
            )
            return
    if (
        "доводчик" in text
        and not re.search(r"замен|поменя|установ|снять|демонт|отсутств|вырван", text)
        and re.search(
            r"ремонт|почини|регулир|слома|закрыв|открыв|хлоп|теч|не работа|неисправ",
            text,
        )
    ):
        yield (
            "шт",
            [r"ремонт, регулировка доводчика"],
            "Восстановление работы существующего доводчика",
        )
        return
    if (
        re.search(r"висит на провод|отвал|болтается|оторвал", text)
        and re.search(r"выключател|ламп|светильник|розетк|плафон|ручк", text)
        and not re.search(r"поменя|замен|разби|разруше", text)
    ):
        yield "шт", [r"закрепление элементов"], "Закрепление существующего изделия"
        return
    if re.search(
        r"\b(?:включить|запустить|включение|запуск) (?:систем\w* )?отоплен", text
    ) and not re.search(
        r"комнат|батаре|радиатор|стояк|квартир|после запуска|локальн", text
    ):
        yield (
            "система",
            [r"запуск системы отопления в мкд"],
            "Предполагается сезонный запуск системы",
        )
        return
    if (
        re.search(r"таймер|по времени|слишком рано|слишком поздно", text)
        and re.search(r"уличн|наружн|дворов", text)
        and re.search(r"освещен|свет|фонар", text)
        and not re.search(r"замен|поменя|установ", text)
    ):
        yield (
            "шт",
            [r"перепрограммирование таймера времени уличного"],
            "Корректировка времени освещения",
        )
        return
    leak = re.search(r"теч|капа|бежит|сочит|топит|затоп", text)
    if "канализац" in text and re.search(r"теч|запах|засор|забит|прочист", text):
        if not re.search(r"наружн|дворов|колодец", text):
            yield (
                "м",
                [r"очистка канализационной сети внутренней"],
                "Засор внутренней сети до 150 мм",
            )
        return
    if (
        "насос" in text
        and leak
        and not re.search(r"без откач|не (?:надо |нужно )?откач|откач\w+ не ", text)
    ):
        yield "чел.-ч", [r"водоотлив насосами\.?$"], "Откачка скопившейся воды насосом"
        return
    if (
        re.search(r"грязевик|фильтр\w* грубой очистки", text)
        and re.search(r"засор|забит|забил|грязн|прочист|промыт|очист|почист", text)
        and re.search(r"вод[аыуе]|гвс|хвс|отоплен", text)
        and not re.search(
            r"замен|поменя|картридж|уже прочищ|без очист|не засор|не забит", text
        )
    ):
        filters = [
            r"очистка вводных фильтров грубой очистки",
            r"очистка фильтров грубой очистки",
        ]
        if "коллектор" in text:
            filters = filters[1:]
        elif re.search(r"ввод|общедом|отоплен", text):
            filters = filters[:1]
        yield (
            "шт",
            filters,
            "Засор грязевика, предполагается очистка фильтра грубой очистки",
        )
        return
    water_pressure = (
        re.search(r"\b(?:хвс|гвс|вод[аыуе]|водоснабжен\w*|крана?)\b", text)
        and re.search(
            r"\b(?:плох|низк|недостаточн)\w* напор|"
            r"\bнапор(?: (?:хвс|гвс|(?:(?:горячей|холодной) )?воды))? (?:слаб|плох|низк|упал|снизил)",
            text,
        )
        and not re.search(
            r"\bне\b|устранен|нормализ|восстановил|газ|пожарн|смесител|аэратор", text
        )
    )
    if water_pressure or re.search(
        r"слаб\w* напор|скачет давлен|низк\w* давлен|перепад\w* давлен", text
    ) or (re.search(r"шум|свист|гудит", text) and re.search(r"клапан|батаре", text)):
        yield (
            "шт",
            [
                r"ревизия регуляторов перепада давления",
                r"очистка вводных фильтров грубой очистки",
                r"очистка фильтров грубой очистки",
            ],
            "Нарушена регулировка давления или пропускная способность узла",
        )
        return
    if re.search(r"из гвс.*холодн|из горяч\w*.*холодн|вместо горячей", text):
        yield (
            "шт",
            [
                r"очистка вводных фильтров грубой очистки",
                r"очистка фильтров грубой очистки",
                r"ревизия регуляторов перепада давления",
            ],
            "Нарушена циркуляция ГВС на вводе или коллекторе",
        )
        return
    if leak and re.search(r"труб|стояк", text):
        size = nominal_diameter(text)
        if not size or size <= 75:
            yield (
                "шт",
                [
                    r"временная заделка свищей и трещин на внутренних трубопроводах.*до 75 мм"
                ],
                "Свищ на трубопроводе до 75 мм",
            )
        else:
            yield (
                "шт",
                [
                    r"временная заделка свищей и трещин на внутренних трубопроводах.*свыше 75 мм"
                ],
                "Свищ на трубопроводе свыше 75 мм",
            )
        return
    if leak and "потол" in text + " " + objects:
        if "штукатур" in text + objects:
            yield (
                "м2",
                [r"ремонт штукатурки потолков"],
                "Локальное повреждение штукатурки от протечки",
            )
        else:
            yield (
                "м2",
                [r"окраска водоэмульсионными составами стен и потолков"],
                "Локальное восстановление окраски от протечки после устранения источника",
            )
        return
    if "фанер" in text and re.search(r"экран|зашить|обшив|закры", text):
        yield "м2", [r"обшивка плитами .*фанер"], "Обшивка проёма фанерой"
        return
    if re.search(r"открыть отоплен|закрыт\w* (?:в )?коллектор|кран закрыт", text):
        yield (
            "шт",
            [r"испытание задвижек на открытие-закрытие"],
            "Проверка хода запорной арматуры",
        )
        return
    if towel_venting(text):
        yield (
            "стояк",
            [r"удаление воздуха из системы теплоснабжения"],
            "По признакам завоздушивания предполагается спуск воздуха из стояка водяного полотенцесушителя",
        )
        return
    if heating_issue(text) or local_heat_loss(text):
        air = r"удаление воздуха из системы теплоснабжения"
        automatic = r"пуско-наладочные работы на системе автоматического регулирования теплопотребления"
        reason = unsupported_procedure(
            text, "Удаление воздуха из системы теплоснабжения"
        )
        if (
            reason
            and reason.startswith("Воздух уже")
            and "стояк" not in text
            and re.search(r"комнат|с радиатор|из радиатор|из батаре|с батаре", text)
            and not re.search(r"не спуска|без спуска", text)
        ):
            yield (
                "стояк",
                [air],
                "После локального спуска в квартире предполагается удаление воздуха из общего стояка",
            )
            return
        if not reason or reason.startswith("По отсутствию"):
            local = "в квартире" in text and not re.search(
                r"общедом|всем доме|подъезд|автоматик|запуск", text
            )
            if (
                local
                or local_heat_loss(text)
                or re.search(r"завоздуш|воздушн\w* пробк", text)
            ):
                yield (
                    "стояк",
                    [air],
                    "Локальное отсутствие тепла, воздушная пробка в стояке",
                )
                return
            yield (
                ("стояк", "МКД"),
                [air, automatic],
                "Нарушение циркуляции или режима отопления",
            )
        elif not re.search(
            r"нет автоматики|без автоматики|автоматик\w* отсутств", text
        ):
            yield (
                "МКД",
                [automatic],
                "После исключения спуска воздуха предполагается корректировка режима отопления",
            )
        return
    if re.search(r"проводк|кабел", text) and re.search(
        r"замен|пролож|прокладк|поменя", text
    ):
        yield (
            "м",
            [
                r"прокладка провода .*в трубе",
                r"прокладка провода .*кабель-канале",
                r"прокладка провода .*на провододержателях",
            ],
            "Способ прокладки принят для планового расчёта",
        )
        return
    if re.search(
        r"мига|тускл|на всех этаж|во всем подъезд|не в ламп", text
    ) and re.search(r"освещен|свет|ламп|табличк|подсвет", text):
        yield "щит", [r"ревизия щитов:"], "Нарушение контакта в цепи питания освещения"
        return
    if re.search(r"ламп|освещен|светильник|\\bсвет\\b", text) and re.search(
        r"не гор|не свет|не работа|перегор|поменя|замен|восстанов", text
    ):
        if re.search(r"наружн|уличн|двор|опоре|столбе", text):
            yield (
                "шт",
                [r"смена ламп в светильниках наружного освещения"],
                "Отказ лампы наружного освещения",
            )
        elif (
            re.search(r"(?:заменить|замена|поменять).*светильник", text)
            and "ламп" not in text
        ):
            pattern = "люминесцент" if "люминесцент" in text else "светодиод"
            yield (
                "шт",
                [r"смена светильников.*" + pattern],
                "Замена светильника целиком",
            )
        else:
            lamps = [
                r"замена ламп .*в закрытых светильниках",
                r"замена ламп .*в открытых светильниках",
            ]
            if not re.search(r"\b[еe]\s*(?:14|27|40)\b|накаливан", text):
                lamps.append(r"смена ламп.*(?:g13|т8|t8)")
            yield "шт", lamps, "Предполагается отказ лампы"
        return
    if "двер" in text and re.search(r"закрыва|открыва|регулир|провис", text):
        patterns = [r"комплексная регулировка двери"]
        if "доводчик" in text:
            patterns.insert(0, r"ремонт, регулировка доводчика")
        yield "шт", patterns, "Нарушение регулировки двери"


def _valve(text, catalog, support):
    if not (
        re.search(
            r"кран|редуктор|воздухоотводчик|клапан сброса воздуха|вентиль|арматур", text
        )
        and re.search(r"капа|теч|бежит|сочит|замен|поменя", text)
        and not re.search(
            r"водоразбор|пожарн|газов|смесител|бачк|прокладк|из крана.*холодн", text
        )
    ):
        return None
    pairs = list(valve_review_pairs(text, catalog.values()))
    if not pairs:
        return None
    # Ограничения соединения и Ду уже проверены при построении пар.
    if not re.search(r"фланцев", text):
        pairs = [p for p in pairs if "муфтов" in normalized(p[0].name)]
    if not pairs:
        return None

    def score(pair):
        counts = [support.get(r.code, 0) for r in pair]
        return min(counts), sum(counts), "до 20 мм" in pair[0].name

    pair = max(pairs, key=score)
    return (
        pair,
        "Плановая замена арматуры. Диапазон Ду и соединение по совместимой паре ПЗР",
    )


def forecast(text, details, catalog, support, trace):
    """Сначала типовой сценарий. За его пределами нужно независимое совпадение по объекту."""
    pair = _valve(text, catalog, support)
    if pair:
        return pair
    allowed = [
        r
        for r in catalog.values()
        if r.code not in EXCLUDED_CODES and not excluded_lamp_change(text, r.name)
    ]
    # При неизвестном источнике в техническом подвале не планируем демонтаж
    # счётчика или арматуры только по голосам соседей. Проверяем локальный вариант
    # для внутренней сети, если он действительно встречается среди аналогов.
    if (
        re.search(r"\b(?:подвал|техподпол)", text)
        and re.search(r"\b(?:протеч|течь|течет|подтек|свищ|капает|бежит вод)", text)
        and not re.search(
            r"дожд|ливн|осадк|грунтов|стен|потол|кровл|окн|канализац|засор|сифон|"
            r"фундамент|затоп|насос|счетчик|кран|вентил|крана|радиатор|батаре|"
            r"арматур|фильтр|фланц|гидроизол|сварк|сухо|нет теч|нет протеч|"
            r"устранили|устранена|без хомут|\bне\b|замен|демонт",
            text,
        )
        and not any(d.get("environment") == "outdoor" for d in details.values())
    ):
        size = nominal_diameter(text)
        large = size and size > 75
        code = "2-153" if large else "2-152"
        rate = catalog.get(code)
        if (
            rate
            and support.get(code, 0)
            and rate.unit == "шт"
            and normalized(rate.name).startswith(
                "временная заделка свищей и трещин на внутренних трубопроводах"
            )
            and ("свыше 75 мм" if large else "до 75 мм") in normalized(rate.name)
        ):
            trace["plan_candidates"] = {code: support[code]}
            return [rate], (
                "Предполагается локальная течь внутреннего трубопровода в подвале. "
                "Планируется временная заделка хомутом, источник течи и диаметр предполагаемые"
            )
    for units, patterns, assumption in _families(text, details):
        options = {}
        for pattern in patterns:
            for rate in allowed:
                if rate.unit in (
                    (units,) if isinstance(units, str) else units
                ) and re.match(pattern, normalized(rate.name)):
                    if rate.code == "2-206" and re.search(
                        r"нет автоматики|без автоматики|автоматик\w* отсутств", text
                    ):
                        continue
                    options[rate.code] = rate
        if options:
            code = max(options, key=lambda c: support.get(c, 0))
            trace["plan_candidates"] = {c: support.get(c, 0) for c in options}
            return [options[code]], assumption
    if len(details) != 1:
        return None
    detail = next(iter(details.values()))
    # Повторный разбор показанных вариантов после отказа. Не используем score как разрешение.
    state = next(iter(trace.get("findings", {}).values()), {})
    attempts = [state, state.get("initial_selection", {})]
    shown = {c["work_id"] for a in attempts for c in a.get("prompt_candidates", [])}
    rejected = {
        c["work_id"] for a in attempts for c in a.get("compatibility_rejected", [])
    }
    env = detail.get("environment", "unknown")
    intent = action_of(text)
    candidates = []
    for rate in allowed:
        if rate.code not in shown - rejected or unrelated_history(text, rate.name):
            continue
        if work_conflicts(text, env, rate.name) or unsupported_procedure(
            text, rate.name
        ):
            continue
        obj = (
            stems(work_object(rate.name))
            & stems(text)
            & stems(detail.get("object", ""))
        )
        if not obj or re.search(
            r"арматур|диаметр|ду\s*\d|свыше|до \d|фланцев", rate.name, re.IGNORECASE
        ):
            continue
        operation = action_of(rate.name)
        if not operation or (intent and operation != intent):
            continue
        if intent or (
            support.get(rate.code, 0) >= 3 and operation in {"repair", "cleaning"}
        ):
            candidates.append(rate)
    if candidates:
        votes = {r.code: support.get(r.code, 0) for r in candidates}
        trace["compatible_after_refusal"] = votes
        winner = max(candidates, key=lambda r: votes[r.code])
        n = votes[winner.code]
        if len(candidates) == 1 or (n >= 3 and list(votes.values()).count(n) == 1):
            return (
                [winner],
                "Повторная сверка объекта, операции и условий показанных расценок после отказа",
            )

    # История и карточка дефекта должны согласоваться. Одного сходства текста недостаточно.
    obj = stems(detail.get("object", "")) & stems(text)
    env = detail.get("environment", "unknown")
    selected = [
        r
        for r in allowed
        if support.get(r.code, 0) >= 3
        and r.code not in rejected
        and (not intent or action_of(r.name) == intent)
        and obj & stems(r.name)
        and not unrelated_history(text, r.name)
        and not unsupported_procedure(text, r.name)
        and not work_conflicts(text, env, r.name)
    ]
    if selected:
        return [
            max(selected, key=lambda r: support[r.code])
        ], "Совпадение объекта заявки, дефекта и исторической работы"
    return None


def reconsider(text, result, support):
    """Когда действие в обращении точнее, чем назначенная моделью операция."""
    if len(result["works"]) != 1 or len(result.get("finding_details", {})) != 1:
        return None
    line = result["works"][0]
    code = line["work_id"]
    if code in EXCLUDED_CODES or re.search(
        r"демонт|установ|разбит|сломал|разруш|разбил", text
    ):
        return None
    if code == "1-172" and line.get("unit") == "м2":
        detail = next(iter(result["finding_details"].values()))
        if pattern := metal_door_paint(
            text, detail.get("object", ""), detail.get("symptom", "")
        ):
            return (
                "м2",
                pattern,
                "Перекраска металлической двери со следами старого покрытия",
            )
    if (
        not re.search(r"замен|поменя", text)
        and re.search(r"болта|отвалива|вырван|отош[её]л|висит на провод", text)
        and re.search(r"ламп|светильник|плафон|выключател|розетк|корпус", text)
        and code != "1-274"
    ):
        return (
            "шт",
            r"закрепление элементов",
            "Восстановление крепления существующего элемента",
        )
    if (
        code in {"1-286", "1-88"}
        and "двер" in text
        and not re.search(
            r"доводчик|металл|стальн|пластик|стекл|алюмин|пвх|замок|замк|уплотнит|комплекс",
            text,
        )
        and re.search(r"закрыва|открыва|регулир|провис|задева|трется", text)
        and support.get("1-59", 0) >= 2
        and support["1-59"] > support.get("1-286", 0)
    ):
        return (
            "шт",
            r"регулировка петель на дверях деревянных",
            "По аналогам предполагается деревянная дверь с нарушением регулировки петель",
        )
    if (
        (
            code in {"2-150", "2-151"}
            and "свар" not in text
            and re.search(r"теч|капа|сочит", text)
        )
        and not line.get("amount_rub")
        and not nominal_diameter(text)
    ):
        return (
            "шт",
            r"временная заделка свищей и трещин на внутренних трубопроводах.*до 75 мм",
            "Локальная течь трубы до 75 мм, предполагается установка хомута",
        )
    if (
        code.startswith("2-")
        and "канализац" in text
        and "засор" in text
        and not re.search(r"наружн|дворов|колодец|сифон", text)
    ) and code != "2-137":
        return (
            "м",
            r"очистка канализационной сети внутренней",
            "Предполагается засор внутренней сети до 150 мм",
        )
    if (
        code == "2-218"
        and not re.search(r"открыт|без плафон|[тt]8|g13|люминесцент", text)
        and support.get("2-219", 0) >= 3
        and support["2-219"] > support.get("2-218", 0)
    ):
        return (
            "шт",
            r"замена ламп .*в закрытых светильниках",
            "По аналогам предполагается закрытый светильник",
        )
    return None
