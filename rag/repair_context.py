"""Признаки первичного обращения для отбора и проверки исторических подсказок."""

import re
from collections import defaultdict
from dataclasses import dataclass

# Только явные несовпадения. Заявка может касаться нескольких систем.
_TOPICS = {
    "heat": r"отоплен|теплоснабж|теплопотреблен|радиатор|батаре|теплоносител",
    "water": r"вод[аыуе]\b|водопровод|х?гвс\b|хвс\b|водоснабж|канализ|фильтр|водоотлив|кран|редуктор|сантех|унитаз|смесител|арматур|труб",
    "electric": r"освещен|ламп|светильник|прожектор|проводк|электропровод|кабел|выключател|розетк|стартер",
    "door": r"двер|доводчик|петел|петл|замок\b|замк",
}


def topics(text: str) -> set[str]:
    return {k for k, pattern in _TOPICS.items() if re.search(r"\b(?:" + pattern + ")", text, re.IGNORECASE)}


def unrelated_history(source: str, title: str) -> bool:
    """Чужая система не должна получать зарезервированное место за счёт истории."""
    request, rate = topics(source), topics(title)
    if re.search(r"\b(?:канализац|водоотвед)", source, re.IGNORECASE) and re.search(
        r"\b(?:засор|теч|протеч|затоп|запах)", source, re.IGNORECASE
    ):
        # Устранение текущей неисправности, профилактика и обработка после ремонта
        # могут идти по отдельным актам. Не резервируем место без явной просьбы.
        if re.search(r"\bпрофилактич", title, re.IGNORECASE) and not re.search(
            r"\bпрофилакт", source, re.IGNORECASE
        ):
            return True
        if re.search(r"\bдезинфекц", title, re.IGNORECASE) and not re.search(
            r"\b(?:дезинф|обеззараж)", source, re.IGNORECASE
        ):
            return True
    if not request or not rate or request & rate:
        if request == {"water"} and re.search(r"\b(?:затоп|топит|откач)", source, re.IGNORECASE):
            return bool(
                re.search(r"\b(?:хомут|крепежн)", title, re.IGNORECASE)
                and not re.search(r"\b(?:хомут|труб)", source, re.IGNORECASE)
            )
        return False
    # Трубопровод и арматура могут относиться как к воде, так и к отоплению.
    if request | rate <= {"heat", "water"}:
        return (
            rate == {"heat"}
            and bool(re.search(r"\b(?:насос|паркинг|канализ|гвс|хвс|водоразбор)", source, re.IGNORECASE))
            and "heat" not in request
        )
    return True


def local_heat_loss(text: str) -> bool:
    """Указан холодный стояк или отдельная комната. Не смешивать с отключением всего дома."""
    text = " ".join(text.lower().replace("ё", "е").split())
    return bool(
        re.search(r"\b(?:стояк|комнат)", text)
        and re.search(
            r"\b(?:отоплен|теплоснабж|радиатор|батаре|теплоносител|стояк\w* холодн|холодн\w* стояк)", text
        )
        and re.search(r"\b(?:холод|не (?:гре|прогре|отаплива)|нет отоплен|отсутств\w* отоплен|еле тепл)", text)
        and not re.search(
            r"\b(?:гвс|хвс|канализ|вод[аыеу]\b|шум|свист|теч|протеч|подтек|капа|замен|ремонт|во всем|весь дом|во всех|засор|воздух|развоздуш|завоздуш|перекрыт|отключ|автоматик|наладк)",
            text,
        )
    )


@dataclass(frozen=True)
class HeatEvidence:
    groups: int
    supporting: int

    @property
    def recommend(self) -> bool:
        # Порог только для порядка проверки, не для назначения работы.
        return self.groups >= 20 and self.supporting / self.groups >= 0.8


def heat_evidence(rows, groups) -> HeatEvidence:
    """Группа похожих заявок даёт один голос. При конфликте внутри группы голос не засчитываем."""
    votes = defaultdict(list)
    for row in rows:
        if local_heat_loss(row["description"]):
            votes[groups[row["task_id"]]].append("2-190" in row["work_codes"])
    return HeatEvidence(len(votes), sum(all(items) for items in votes.values()))
