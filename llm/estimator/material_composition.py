"""Материалы из состава работы ПЗР — без модели (EXP-C9).

В «составе работ» расценки часто прямо сказано, что ставится: «Установка эластичной накладки
с закреплением хомутом» (2-152), «Вставить линейную светодиодную лампу» (2-228), «Установка нового
светильника» (2-224). Эти предметы становятся запросами к прайсам — как потребности от модели:
дальше обычный подбор товаров (этап 3) и проверка «работа ↔ материал».

Берутся только фразы установки/замены: в фразах «снятие», «демонтаж», «отсоединение» ничего
не покупается. Покупаемый предмет узнаётся по основе слова из общего списка видов товаров
(не по 10 заявкам АВР); вместе с ним берётся одно прилагательное перед ним («светодиодную лампу»).
"""

import re
from decimal import Decimal

from llm.estimator.compatibility import action_of
from llm.estimator.quantities import product, work_product

# Фразы, где что-то ставится (новое): «установка …», «смена/замена …», «с заменой …», «с закреплением …», «вставить …».
_ACTION = re.compile(r"(установк|установить|смен|замен|креплен|вставит|монтаж(?!.*демонтаж))", re.IGNORECASE)
_SKIP = re.compile(r"(сняти|снять|демонтаж|отсоедин|отключ|проверк)", re.IGNORECASE)
# Основы слов покупаемых изделий и расходников (виды товаров в прайсах сантехники и электрики).
_ITEMS = ("накладк|прокладк|хомут|заглушк|крышк|кран|вентил|задвижк|фильтр|картридж|ламп|светильник|патрон|"
          "розетк|выключател|автомат|кабел|провод|гильз|изолент|герметик|дюбел|саморез|болт|замок|петл|ручк|"
          "доводчик|уплотнител|стекл|сифон|смесител|подводк|сгон|муфт|фитинг|прокладк|клапан|манометр|термометр|"
          "плафон|рассеивател|драйвер|блок питани|лент")
# Прилагательное — по окончанию, но не отглагольное слово на -ием/-нием («закреплением хомутом»).
# Предмет после предлога «в/на/из/к» — место работы, а не покупка («ламп в светильниках»).
_ITEM = re.compile(rf"(?<!\bв )(?<!\bна )(?<!\bиз )(?<!\bк )"
                   rf"(?:(\w+(?<!ием)(?:ую|ой|ый|ий|ая|ое|ых|ые|ими|ым|ом))\s+)?\b((?:{_ITEMS})\w*)", re.IGNORECASE)
# Не предмет: прилагательное от основы («муфтовой арматуры», «кабельной коробки») и «прокладка трубопроводов/кабеля» — действие.
_NOT_ITEM = re.compile(r"(\w+(ой|ый|ий|ая|ую|ое|ых|ые)$)|(^прокладк\w*$)", re.IGNORECASE)
REASON = "состав работы ПЗР"


def composition_items(composition: str) -> list[str]:
    """Достаёт покупаемые предметы из состава работы.

    Принимает: composition — текст «состава работ» расценки.
    Возвращает: запросы к прайсам без повторов, например ["эластичной накладки", "хомутом"].
    """
    found: list[str] = []
    for sentence in re.split(r"[\n;]|\d+\.\s*", composition or ""):
        if not _ACTION.search(sentence) or _SKIP.search(sentence) or "при необходимости" in sentence.lower():
            continue
        # Подключение имеющихся проводов к новому прибору не требует их покупки.
        sentence = re.sub(r"\b(?:подсоединени|подключени)\w*\s+проводов\b", "", sentence, flags=re.I)
        for adjective, noun in _ITEM.findall(sentence):
            if _NOT_ITEM.search(noun):
                continue
            # «нового светильника» — прилагательное «новый» ничего не говорит о товаре.
            query = noun if not adjective or adjective.lower().startswith("нов") else f"{adjective} {noun}"
            if query.lower() not in (q.lower() for q in found):
                found.append(query)
    return found


def add_composition_needs(needs: list[dict], works: list[dict], compositions: dict[str, str]) -> list[dict]:
    """Добавляет потребности по составу каждой работы, если похожего запроса ещё нет.

    Принимает:
        needs — потребности (изменяется на месте);
        works — основные строки сметы (work_id, finding_id, name, unit, quantity);
        compositions — {код работы: состав работ}.
    Возвращает: список добавленных потребностей (для трассировки).
    """
    added = []
    for line in works:
        if action_of(line["name"]) == "removal":
            continue
        own = [n["query"].lower() for n in needs if (n["finding_id"], n["work_id"]) == (line["finding_id"], line["work_id"])]
        for query in composition_items(compositions.get(line["work_id"], "")):
            if line["work_id"] in {"2-152", "2-153"} and "накладк" in query.lower() and any(
                re.search(r"резин|пластин|прокладк", q) for q in own
            ):
                continue
            if line["work_id"] == "2-228" and query.lower() == "крышки":
                # Состав расценки предусматривает снятие и обратную установку крышки.
                continue
            kind = product(query)
            if kind in {"switch", "socket"} and "выключателей и розеток" in line["name"].lower():
                # В составе написано «или». Предмет выбирается по исходной заявке.
                continue
            if kind and any(product(q) == kind for q in own):
                continue
            if work_product(line["name"]) == "lamp" and re.search("плафон|стекл", query, re.I):
                # Снятие и обратное закрепление плафона не требуют покупки нового.
                continue
            stem = _ITEM.search(query).group(2).lower()[:5]
            if any(stem in q for q in own):
                continue  # модель или чек-лист уже запросили такой предмет
            need = {
                "need_id": f"m{len(needs) + 1}", "finding_id": line["finding_id"], "work_id": line["work_id"],
                "work_name": line["name"], "work_unit": line["unit"], "work_quantity": line["quantity"],
                # Контекст работы помогает поиску: «крышки» → «крышки (Установка крышки на коробке кабельной…)».
                "query": "лампа" if kind == "lamp" else (
                    f"{query} {line['name'][:60]}" if " " not in query else query),
                "qty_per_work_unit": str(Decimal("1")), "unit": "шт", "consumable": False, "reason": REASON,
            }
            needs.append(need)
            own.append(query.lower())
            added.append(need)
    return added
