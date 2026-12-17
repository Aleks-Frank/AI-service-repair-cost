"""Проверка количества штучных изделий по первичному тексту или осмотру."""

import re
from dataclasses import dataclass

from llm.estimator.compatibility import work_object

# Общий словарь для расценки, источника количества и основного изделия в материалах.
_OBJECTS = {
    "lamp": r"ламп(?:очк|очек)?(?:а|ы|у|е|и|ам|ами|ах)?",
    "fixture": r"светильник\w*|прожектор\w*",
    "sink": r"раковин\w*|умывальник\w*",
    "valve": r"кран(?:а|ы|ов|у|е|ами|ах)?|вентил(?:ь|я|и|ей)|задвиж\w*|арматур\w*|клапан\w*",
    "socket": r"розет(?:к\w*|ок)",
    "switch": r"выключател\w*",
    "mixer": r"смесител\w*",
    "toilet": r"унитаз\w*",
    "bath": r"ванн(?:а|ы|у)?",
    "meter": r"сч[её]тчик\w*|водомер\w*",
    "radiator": r"радиатор\w*",
    "starter": r"стартер\w*",
    "timer": r"таймер\w*",
    "grate": r"реш[её]т(?:к\w*|ок)",
    "stop": r"ограничител\w*|стопор\w*",
    "shade": r"плафон\w*",
    "cartridge": r"картридж\w*|фильтрующ\w+\s+элемент\w*|элемент\w*\s+фильтрации",
    "handle": r"руч(?:к\w*|ек)",
    "filter": r"фильтр(?:а|ы|ов|у|е|ам|ах)?|грязевик\w*",
    "pump": r"насос(?:а|ы|ов|у|е|ам|ах)?",
    "closer": r"доводчик\w*",
    "riser": r"стояк(?:а|и|ов|у|е|ам|ах)?",
}
_OBJECT = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _OBJECTS.items()) + r")\b",
    re.IGNORECASE,
)


def product(text: str) -> str | None:
    match = _OBJECT.search(text)
    return match.lastgroup if match else None


def work_product(name: str, context: str = "") -> str | None:
    if re.match(r"^замена, установка (?:дверной )?ручки", name, re.IGNORECASE):
        return "handle"
    if re.match(r"^замена фильтрующих элементов", name, re.IGNORECASE):
        return "cartridge"
    if re.match(r"^очистка (?:вводных )?фильтров", name, re.IGNORECASE):
        return "filter"
    if re.match(r"^(?:установка \(перенос\)|демонтаж) дренажных насосов", name, re.IGNORECASE):
        return "pump"
    if re.match(r"^модернизация .*светильника.*на 1 лампу", name, re.IGNORECASE):
        return "lamp"
    if re.match(r"^Удаление воздуха из системы теплоснабжения", name, re.IGNORECASE):
        return "riser"
    if re.match(
        r"^(?:смена|установка|демонтаж):? выключателей(?: и|,) розеток",
        name,
        re.IGNORECASE,
    ):
        # Общая расценка ПЗР. В ней два возможных предмета, нужен один из текста.
        kinds = {m.lastgroup for m in _OBJECT.finditer(context)} & {"switch", "socket"}
        return next(iter(kinds)) if len(kinds) == 1 else None
    # Числительные не должны занимать место в именной группе из трёх слов.
    if re.match(r"^установка/замена ограничителя", name, re.IGNORECASE):
        return "stop"
    obj = work_object(re.sub(rf"\b{_NUMBER}\b", "", name, flags=re.IGNORECASE))
    if re.search(
        r"\b(?:узл|узел|проклад|крышк|ручк|патрон|сифон|подводк|корпус|провод|драйвер)",
        obj,
    ):
        return None
    return product(obj)


_NUMBERS = {
    "один": 1,
    "одну": 1,
    "одна": 1,
    "одно": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трех": 3,
    "трёх": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
}
_NUMBER = r"(?:[1-9]\d{0,3}|" + "|".join(_NUMBERS) + r")"
_ADJ = r"(?:дренажн|вводн|металлическ|дверн|светодиодн|люминесцентн|уличн|нов|стар|неисправн|перегоревш|треснувш|разбит|сломанн|настенн|потолочн|муфтов|шаров|запорн|фланцев|электрическ)\w*"
_COUNT = re.compile(
    rf"(?<![\w№])(?P<num>{_NUMBER})(?:\s+(?P<ones>{_NUMBER}))?\s+"
    rf"(?:шт\.?\s+)?(?:{_ADJ}\s+){{0,3}}{_OBJECT.pattern}",
    re.IGNORECASE,
)
_AFTER = re.compile(
    rf"{_OBJECT.pattern}\s*[-–—:=]?\s*(?P<num>{_NUMBER})\s*шт\b", re.IGNORECASE
)
_AFTER_SPEC = re.compile(
    rf"{_OBJECT.pattern}(?:\s*[-,]?\s*(?:[еe]\s*(?:14|27|40)|[tт]\s*(?:5|8|12)|g(?:u|x)?\s*\d+|\d+\s*(?:вт|w))){{1,4}}"
    rf"\s*[-–—:=]\s*(?P<num>{_NUMBER})\s*шт\b",
    re.IGNORECASE,
)
_PART = re.compile(
    rf"\bиз\s+(?P<total>{_NUMBER})\s+{_OBJECT.pattern}\s+"
    rf"(?:перегорел[аио]?|не\s+(?:работа[ею]т|гор(?:ит|ят))|заменить|поменять|"
    rf"(?P<working>(?:работа[ею]т|гор(?:ит|ят))\s+только))\s+"
    rf"(?P<part>{_NUMBER})(?:\s+шт)?(?=\s*(?:$|[.!?(]))",
    re.IGNORECASE,
)
_ACTION = re.compile(
    r"\b(?:замен\w*|смен\w*|поменя\w*|установ\w*|демонт\w*|снять|перегор\w*|"
    r"модернизир\w*|опломбир\w*|очист\w*|прочист\w*|промыть|перепрограмм\w*|отрегулир\w*|регулировк\w*|нужны|требуются|"
    r"не\s+(?:гор\w*|свет\w*|работа\w*)|неисправн\w*|сломал\w*|разбит\w*)\b",
    re.IGNORECASE,
)
_LOCATION = re.compile(r"\b(?:в|на|у|возле)\s+([^,.;\n]{2,45})", re.IGNORECASE)


@dataclass(frozen=True)
class Count:
    value: int
    evidence: str


def _number(token: str) -> int:
    return int(token) if token.isdigit() else _NUMBERS[token.lower()]


def mentions_count(text: str, kind: str) -> bool:
    """Есть ли привязанное число, в том числе в неоднозначном контексте."""
    return any(
        m.group(kind)
        for pattern in (_COUNT, _AFTER, _AFTER_SPEC)
        for m in pattern.finditer(text)
    )


_PLACES = rf"(?P<count>{_NUMBER})(?:-х)?\s+(?:этажах|подъездах|холлах|комнатах|опорах|столбах|светильниках|площадках|фильтрах|корпусах|дверях|помещениях|секциях|машино-местах)"
_PLACE_LIST = (
    r"(?P<places>\d{1,3}(?:(?:\s*,\s*|\s+и\s+)\d{1,3})+)\s+(?:этажах|подъездах|секциях|площадках|помещениях)"
)
_DISTRIBUTE = rf"(?P<prep>на|в)\s+(?:кажд\w*\s+из\s+)?(?:{_PLACES}|{_PLACE_LIST})"


def stop_floor_count(text: str) -> int | None:
    """Плановая оценка по этажам для одной двери на этаж, не явное число изделий."""
    if mentions_count(text, "stop") or re.search(
        r"\b(?:кроме|только|между|по\b|из них|всего|один|одного|частичн|шт\b|или\b|либо\b)",
        text, re.IGNORECASE,
    ):
        return None
    places = list(re.finditer(rf"\bна\s+{_PLACE_LIST}\b", text, re.IGNORECASE))
    if len(places) != 1 or not places[0][0].lower().endswith("этажах"):
        return None
    if not re.search(r"\b(?:стопор|ограничител)\w*\s+(?:двер\w*\s+)?$", text[:places[0].start()], re.IGNORECASE):
        return None
    floors = [int(n) for n in re.findall(r"\d+", places[0]["places"])]
    if 0 not in floors and len(set(floors)) == len(floors):
        return len(floors)
    return None


def distributed_count(text, match):
    """Множитель допустим только при явном «по N» и названном числе мест или их перечне."""
    left, right = text[: match.start()], text[match.end() :]
    if not re.search(r"\bпо\s+$", left, re.IGNORECASE) or match.groupdict().get("ones"):
        return None
    if re.search(
        r"\b(?:кроме|только|не надо|не нужно|не требуется|из них|всего|запас|уже|не менять|не замен|примерно|около|не установ|не помен|заменили|установлены|частично)",
        text,
        re.IGNORECASE,
    ):
        return None
    locations = list(re.finditer(rf"\b{_DISTRIBUTE}\b", text, re.IGNORECASE))
    if len(locations) != 1:
        return None
    place = locations[0]
    if re.search(r"фильтрах|корпусах", place[0], re.IGNORECASE) and not match["cartridge"]:
        return None
    if re.search(r"светильниках", place[0], re.IGNORECASE) and not match["lamp"]:
        return None
    if re.search(r"дверях", place[0], re.IGNORECASE) and not (match["handle"] or match["stop"] or match["closer"]):
        return None
    if place.end() < match.start():
        gap = text[place.end() : match.start()]
        if not re.fullmatch(
            r"\s*,?\s*(?:(?:заменить|поменять|установить|не горят|перегорели)\s+)?по\s+",
            gap,
            re.IGNORECASE,
        ):
            return None
    elif place.start() < match.end() or right[: place.start() - match.end()].strip():
        return None
    if place["places"]:
        numbers = re.findall(r"\d+", place["places"])
        if len(set(map(int, numbers))) != len(numbers):
            return None
        places = len(numbers)
    else:
        places = _number(place["count"])
    total = places * _number(match["num"])
    evidence = text[
        min(place.start(), match.start() - 3) : max(place.end(), match.end())
    ]
    if 1 < places <= 100 and total <= 1000 and len(evidence) <= 300:
        return Count(total, evidence)
    return None


def explicit_count(text: str, kind: str, *, inspection: bool = False) -> Count | None:
    """Суммируем лишь раздельные места. В конструкции «из N» нужен явный размер части."""
    matches = sorted(
        [*_COUNT.finditer(text), *_AFTER.finditer(text), *_AFTER_SPEC.finditer(text)],
        key=lambda m: m.start(),
    )
    if (
        len(own := [m for m in matches if m.group(kind)]) == 1
        and (inspection or _ACTION.search(text))
    ):
        distributed = distributed_count(text, own[0])
        if distributed:
            return distributed
    part = _PART.search(text)
    if part and part.group(kind) and len(matches) == 1:
        total, number = _number(part["total"]), _number(part["part"])
        damaged = total - number if part["working"] else number
        if 0 < damaged <= total:
            return Count(damaged, part[0])
    hits = []
    for match in matches:
        if not match.group(kind):
            continue
        left, right = text[: match.start()], text[match.end() :]
        context = (
            re.split(r"[.;\n]", left)[-1] + match[0] + re.split(r"[.;\n]", right)[0]
        )
        value = _number(match["num"])
        if ones := match.groupdict().get("ones"):
            if not (20 <= value <= 90 and value % 10 == 0 and _number(ones) < 10):
                return None
            value += _number(ones)
        if kind == "riser" and re.search(
            r"\b(?:спустить|стравить|удалить|выпустить|сбросить|сброс|удаление|спуск) воздух[а]?\s+(?:из|с)\s+$",
            left,
            re.IGNORECASE,
        ):
            if re.search(
                r"\b(?:не|без|только|кроме)\b", context, re.IGNORECASE
            ) or re.match(r"\s+из\b", right, re.IGNORECASE):
                return None
            hits.append((match, value))
            continue
        if (not inspection and not _ACTION.search(context)) or re.search(
            r"\b(?:не\s+(?:замен|меня)|заменили|установлен[оы]|остал[ио]|из\s+них|только\s+од|"
            r"одн[ау]\s+из|не\s+требу|кроме|запасн|часть\b)",
            context,
            re.IGNORECASE,
        ):
            return None
        if re.search(rf"\b(?:из|среди)\s+{_NUMBER}\s+", context, re.IGNORECASE):
            return None
        if re.search(
            r"(?:\d\s*[-–—.,/]\s*|\b(?:из|по|до|около|примерно|или|от|всего|было|стоит|имеется|также\s+есть|не)\s+)$",
            left,
            re.IGNORECASE,
        ):
            return None
        if re.match(
            r"\s*(?:из\b|всего\b|исправн|работают\b|не\s+нужно|не\s+надо)",
            right,
            re.IGNORECASE,
        ):
            return None
        hits.append((match, value))
    if not hits:
        return None
    if len(hits) == 1:
        m, value = hits[0]
        return Count(value, m[0])
    # Для сложения нужны независимые фразы с разными местами, в каждой названо изделие.
    places = set()
    for m, _ in hits:
        left = re.split(r"[,.;\n]|\sи\s", text[: m.start()])[-1]
        right = re.split(r"[,.;\n]|\sи\s", text[m.end() :])[0]
        place = _LOCATION.search(right) or _LOCATION.search(left)
        if not place:
            return None
        key = _ACTION.split(place[1])[0].strip().lower()
        if not key or key in places:
            return None
        places.add(key)
    evidence = text[hits[0][0].start() : hits[-1][0].end()]
    return Count(sum(v for _, v in hits), evidence) if len(evidence) <= 500 else None
