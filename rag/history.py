"""Локальный поиск кодов ПЗР и техники по похожим обращениям. Не читает суммы, материалы и фото."""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from llm.estimator.equipment_catalog import EQUIPMENT_CATALOG
from rag.request_classifier import clean_description
from rag.repair_context import HeatEvidence, heat_evidence

DEFAULT_HISTORY = Path("data/validation/history_v3/history.json")
EXCLUDED_CODES = {"1-282", "1-284", "3-1"}


@dataclass(frozen=True)
class Suggestion:
    code: str
    support: int
    weight: float


# Совпадение по месту («в подвале», «в подъезде») может доминировать над самим дефектом.
_LOCATION = re.compile(
    r"\b(?:подъезд|этаж|подвал|квартир)(?:а|у|е|ом|ы|ов|ах|и|ей)?\b|\bсо слов заявителя\b"
)


def _text(value: str) -> str:
    text = clean_description(value).casefold().replace("ё", "е")
    return " ".join(_LOCATION.sub(" ", text).split())


def verify_evidence(entries, evidence):
    """Проверяем все исходные строки. Скрыть 1-282 только в списке поисковых меток недостаточно."""
    if len(entries) != len(evidence):
        raise ValueError("Неполная сверка истории")
    for row in entries:
        lines = evidence[str(row["task_id"])]["mapped"]
        codes = list(dict.fromkeys(c for c in lines if c and c not in EXCLUDED_CODES))
        if "1-282" in lines or codes != row["work_codes"]:
            raise ValueError("В истории присутствует 1-282 или коды не соответствуют АВР")


class HistoryIndex:
    """Индекс строится один раз на процесс. В результатах нет текстов и ID соседей."""

    def __init__(self, rows: list[dict], *, reserved_ids=()):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.ids = []
        self.codes = []
        self.equipment = []
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        seen = set(reserved_ids)
        texts = []
        if not isinstance(rows, list) or not rows:
            raise ValueError("Ожидался непустой список исторических заявок")
        for n, row in enumerate(rows, 1):
            if not isinstance(row, dict) or set(row) - {"equipment_codes"} != {"task_id", "description", "work_codes"}:
                raise ValueError(f"Недопустимые поля истории в записи {n}")
            task, description, codes = row["task_id"], row["description"], row["work_codes"]
            if type(task) is not int or task <= 0 or task in seen:
                raise ValueError(f"Некорректный, повторный или зарезервированный ID в записи {n}")
            text = _text(description) if isinstance(description, str) else ""
            if not re.search(r"[а-яa-z]{2}", text):
                raise ValueError(f"Пустое описание в записи {n}")
            if not isinstance(codes, list) or not codes or any(
                not isinstance(c, str) or not re.fullmatch(r"[1-3]-[0-9]+(?:\.[0-9]+)?", c)
                or c in EXCLUDED_CODES for c in codes
            ):
                raise ValueError(f"Некорректный или служебный код в записи {n}")
            equipment = row.get("equipment_codes", [])
            if not isinstance(equipment, list) or any(
                    not isinstance(c, str) or c not in EQUIPMENT_CATALOG for c in equipment):
                raise ValueError(f"Неизвестный код техники в записи {n}")
            self.equipment.append(tuple(dict.fromkeys(equipment)))
            seen.add(task)
            self.ids.append(task)
            self.codes.append(tuple(dict.fromkeys(codes)))
            texts.append(text)
        self.matrix = self.vectorizer.fit_transform(texts)
        self.sha256 = None
        self.heat: HeatEvidence | None = None

    @classmethod
    def load(cls, path: Path = DEFAULT_HISTORY, *, reserved_ids=()):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        held = set(reserved_ids)
        manifest_path = path.with_name("manifest.json")
        entries = json.loads(raw)
        groups = {}
        if manifest_path.exists() or path == DEFAULT_HISTORY:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["sha256"].get(path.name) != sha:
                raise ValueError("История не соответствует манифесту набора")
            held.update(int(case.removeprefix("АВР-")) for case in manifest["ids"])
            if "evidence.json" in manifest["sha256"]:
                evidence = path.with_name("evidence.json").read_bytes()
                if hashlib.sha256(evidence).hexdigest() != manifest["sha256"]["evidence.json"]:
                    raise ValueError("Изменены основания исторических кодов")
                mapped = json.loads(evidence)
                verify_evidence(entries, mapped)
                groups = {int(k): row["group"] for k, row in mapped.items() if row.get("group") is not None}
        index = cls(entries, reserved_ids=held)
        index.sha256 = sha
        if groups.keys() == set(index.ids):
            index.heat = heat_evidence(entries, groups)
        return index

    def search(self, text: str, *, exclude_id: int | None = None, neighbors: int = 20,
               limit: int = 6, min_similarity: float = 0.2) -> list[Suggestion]:
        return self.search_with_equipment(text, exclude_id=exclude_id, neighbors=neighbors,
                                          limit=limit, min_similarity=min_similarity)[0]

    def search_with_equipment(self, text: str, *, exclude_id: int | None = None, neighbors: int = 20,
                              limit: int = 6, min_similarity: float = 0.2) -> tuple[list[Suggestion], list[Suggestion]]:
        """Общие соседи, отдельные голоса для ПЗР и техники. Техника служит подсказкой для проверки."""
        if neighbors < 1 or limit < 1 or not 0 <= min_similarity <= 1:
            raise ValueError("Некорректные параметры поиска по истории")
        text = _text(text)
        if not re.search(r"[а-яa-z]{2}", text):
            return [], []
        query = self.vectorizer.transform([text])
        scores = (self.matrix @ query.T).tocoo()
        hits = [(float(score), int(i)) for i, score in zip(scores.row, scores.data)
                if self.ids[i] != exclude_id and score >= min_similarity]
        hits.sort(key=lambda hit: (-hit[0], self.ids[hit[1]]))

        def vote(labels, threshold):
            weights, support = Counter(), Counter()
            for score, i in hits[:neighbors]:
                if score >= threshold:
                    for code in labels[i]:
                        weights[code] += score**2
                        support[code] += 1
            ranked = sorted(weights, key=lambda c: (-weights[c], -support[c], c))
            return [Suggestion(c, support[c], round(weights[c], 6)) for c in ranked[:limit]]

        return vote(self.codes, min_similarity), vote(self.equipment, max(0.5, min_similarity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_HISTORY, help="локальная история JSON")
    parser.add_argument("-d", "--description", help="пример описания для поиска")
    parser.add_argument("--task-id", type=int, help="исключить саму заявку из поиска")
    args = parser.parse_args()
    index = HistoryIndex.load(args.file)
    print(f"Заявок {len(index.ids)}, кодов ПЗР {len(set().union(*index.codes))}")
    if args.description:
        works, equipment = index.search_with_equipment(args.description, exclude_id=args.task_id)
        print(json.dumps({"works": [asdict(h) for h in works], "equipment": [asdict(h) for h in equipment]}, indent=2))


if __name__ == "__main__":
    main()
