"""Локальные наблюдения из актов. Применяются только к уже выбранным работам."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

# Проверенные по ПЗР предметы работы. Материалы, не указанные в этой таблице,
# остаются в исходных наблюдениях по акту. Не раздаём их всем работам.
TARGETS = {
    "2-218": ("лампа",),
    "2-219": ("лампа",),
    "2-220": ("лампа",),
    "2-221": ("лампа",),
    "2-223": ("светильник",),
    "2-224": ("светильник",),
    "2-226": ("светильник",),
    "2-227": ("светильник",),
    "2-232": ("светильник",),
    "2-228": ("лампа", "клеммник", "провод"),
    "2-233": ("стартер",),
    "2-149": ("хомут",),
    "2-152": ("хомут", "пластина"),
    "1-87": ("доводчик",),
    "1-75": ("пружина",),
    "1-76": ("пружина",),
    "2-216": ("датчик",),
    "1-56": ("ограничитель",),
    "1-65": ("замок",),
    "1-66": ("замок",),
    "1-67": ("замок",),
    "1-295": ("ручка",),
    "1-270": ("пломба",),
    "1-169": ("грунтовка",),
    "1-170": ("шпатлевка",),
    "1-171": ("краска",),
}
# Дополнительные возможные потребители, включая работы с несколькими видами изделий.
AMBIGUOUS = {
    "лампа": {"2-245", "2-223", "2-224", "2-226", "2-227", "2-232"},
    "провод": {"2-220", "2-223", "2-224", "2-226", "2-227", "2-232"},
    "клеммник": {"2-220", "2-223", "2-224", "2-226", "2-227", "2-232"},
}
# Ограниченный набор одноштучных изделий. Сверяемся также с названием и единицей в базе.
PRODUCTS = {
    "лампа": (r"\bламп(?:очк|очек)?(?:а|ы|у|е|и|ам|ами|ах)?\b", "лампа"),
    "светильник": (r"\b(?:светильник|прожектор)", "светильник"),
    "стартер": (r"\bстартер", "стартер для люминесцентной лампы"),
    "пружина": (r"\bпружин", "пружина дверная"),
    "датчик": (r"\bдатчик", "датчик движения"),
    "ограничитель": (r"\b(?:ограничител|стопор)", "ограничитель открывания двери"),
    "замок": (r"\b(?:замок|замк)", "замок"),
    "ручка": (r"\bручк", "ручка скоба дверная"),
    "доводчик": (r"\bдоводчик", "доводчик дверной"),
    "пломба": (r"\bпломб[аыау]?\b", "пломба для счётчика"),
    "хомут": (r"\bхомут", "хомут"),
}


def owners(codes):
    """Только одна подходящая работа для вида материала. Не зависит от факта списания."""
    codes = tuple(codes)
    counts = Counter(k for c in codes for k in TARGETS.get(c, ()))
    return {
        k: c
        for c in codes
        for k in TARGETS.get(c, ())
        if counts[k] == 1 and not set(codes).intersection(AMBIGUOUS.get(k, ()))
    }


def consistent(row):
    return (
        row["kind"] in PRODUCTS
        and row["unit"] == "шт"
        and row["groups_with_material"] >= 10
        and row["frequency"] >= 0.8
        and row["one_share"] >= 0.9
    )


ACCESSORIES = {
    "провод": (
        "м",
        r"\b(?:провод(?:а|ов|ом|ами)?\b|кабел)",
        "провод установочный",
        "wire",
    ),
    "клеммник": (
        "шт",
        r"\b(?:клемм|зажим|соединител)",
        "клеммник для соединения проводов",
        "terminal",
    ),
}


def accessory_quantity(unit, volume, ratio):
    value = Decimal(str(volume)) * Decimal(str(ratio))
    return value.quantize(Decimal(1), rounding=ROUND_HALF_UP) if unit == "шт" else value


@dataclass(frozen=True)
class MaterialHistory:
    rules: dict
    sha256: str
    volumes: dict = field(default_factory=dict)
    lamp_bases: dict = field(default_factory=dict)
    accessories: dict = field(default_factory=dict)
    bundles: dict = field(default_factory=dict)
    location_profile: dict = field(default_factory=dict)
    cost_checks: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, reserved_ids=()):
        meta = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if path.name != "materials.json" or digest != meta["sha256"][path.name]:
            raise ValueError("Нарушена контрольная сумма справочника материалов")
        data = json.loads(raw)
        ids = meta["ids"]
        if (
            data.get("version") != 2
            or len(set(ids)) != data["summary"]["checked"]
            or len(ids) != len(set(ids))
            or not all(type(i) is int and i > 0 for i in ids)
            or data.get("ids_sha256")
            != hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        ):
            raise ValueError("Неизвестная версия или состав справочника материалов")
        if set(reserved_ids).intersection(meta["ids"]):
            raise ValueError("Заявка входит в историю материалов")
        if (
            hashlib.sha256(Path("data/PZR/ПЗР.xlsx").read_bytes()).hexdigest()
            != meta["sources"]["data/PZR/ПЗР.xlsx"]
        ):
            raise ValueError("Изменился ПЗР для справочника материалов")
        return cls(
            {(r["code"], r["kind"]): r for r in data["profiles"] if consistent(r)},
            digest,
            {
                (r["code"], r["scope"]): r
                for r in data.get("volumes", [])
                if r.get("use_for_plan", True)
            },
            data.get("lamp_bases", {}),
            {
                r["kind"]: r
                for r in data.get("accessories", [])
                if r["enabled"] and r["kind"] in ACCESSORIES
            },
            {
                (r["code"], r["other"]): r
                for r in data.get("bundles", [])
                if r["enabled"]
            },
            data.get("location_profile", {}),
            {r["code"]: r for r in data.get("volumes", []) if r["scope"] == "all"},
        )

    def supplement(self, needs, works, source=""):
        """Дополняем только пропуски. Цены, артикулы и объёмы старых актов сюда не переносятся."""
        log = []
        codes = [line["work_id"] for line in works]
        for kind, code in owners(codes).items():
            rule = self.rules.get((code, kind))
            if not rule:
                continue
            line = next(w for w in works if w["work_id"] == code)
            event = {
                "code": code,
                "kind": kind,
                "support": rule["with_material"],
                "cases": rule["cases"],
            }
            log.append(event)
            if (
                line["name"] != rule["name"]
                or line["unit"] != rule["work_unit"]
                or line["unit"] not in ("шт", "лампа")
            ):
                event["status"] = "catalog_mismatch"
                continue
            pattern, query = PRODUCTS[kind]
            if any(re.search(pattern, n["query"], re.IGNORECASE) for n in needs):
                event["status"] = "already_requested"
                continue
            if (
                line.get("quantity_status") not in {"confirmed", "counted"}
                and not line.get("provisional")
                and line.get("quantity_source") != "history"
                or not line.get("quantity")
            ):
                event["status"] = "check_quantity"
                continue
            if code == "2-228":
                query = "лампа светодиодная линейная"
            need = {
                "need_id": f"m{len(needs) + 1}",
                "finding_id": line["finding_id"],
                "work_id": code,
                "work_name": line["name"],
                "work_unit": line["unit"],
                "work_quantity": line["quantity"],
                "query": query,
                "qty_per_work_unit": "1",
                "unit": "шт",
                "consumable": False,
                "reason": "история списаний и предмет работы ПЗР",
            }
            if kind in {"стартер", "доводчик", "хомут", "пломба"}:
                need["product"] = kind
            elif code == "2-228":
                need["product"] = "lamp"
            needs.append(need)
            event.update(status="added", need_id=need["need_id"])
        if codes.count("2-228") == 1 and self.accessories and not set(codes).intersection(AMBIGUOUS["провод"]):
            self._lighting_accessories(needs, works[codes.index("2-228")], log, source)
        return log

    def _lighting_accessories(self, needs, line, log, source):
        if (
            not line.get("quantity")
            or line["unit"] != "лампа"
            or not (
                line.get("quantity_status") in {"confirmed", "counted"}
                or line.get("provisional")
                or line.get("quantity_source") == "history"
            )
        ):
            return
        for kind, rule in self.accessories.items():
            unit, pattern, query, product = ACCESSORIES[kind]
            if line["name"] != rule["name"] or rule["unit"] != unit:
                continue
            if re.search(pattern, source, re.IGNORECASE):
                continue
            existing = [
                n for n in needs if n["work_id"] == line["work_id"] and n["finding_id"] == line["finding_id"]
                and re.search(pattern, n["query"], re.IGNORECASE)
            ]
            if len(existing) > 1 or (existing and existing[0].get("planned_need_qty")):
                continue
            ratio = rule["ratio"]
            total = accessory_quantity(unit, line["quantity"], ratio)
            if total <= 0:
                continue
            note = f"{kind.capitalize()} по истории модернизации, {ratio} {unit} на лампу, всего {total} {unit}."
            if existing:
                need = existing[0]
                if need["unit"] != unit:
                    continue
                log.append(
                    {
                        "code": line["work_id"],
                        "kind": kind,
                        "status": "adjusted",
                        "previous_ratio": need["qty_per_work_unit"],
                        "need_id": need["need_id"],
                    }
                )
                need.update(
                    product=product,
                    qty_per_work_unit=str(ratio),
                    planned_need_qty=str(total),
                    consumable=False,
                    planning_assumption=note,
                )
                continue
            needs.append(
                {
                    "need_id": f"m{len(needs) + 1}",
                    "finding_id": line["finding_id"],
                    "work_id": line["work_id"],
                    "work_name": line["name"],
                    "work_unit": line["unit"],
                    "work_quantity": line["quantity"],
                    "query": query,
                    "product": product,
                    "qty_per_work_unit": str(ratio),
                    "unit": unit,
                    "consumable": False,
                    "planned_need_qty": str(total),
                    "reason": note,
                    "planning_assumption": note,
                }
            )
            log.append(
                {
                    "code": line["work_id"],
                    "kind": kind,
                    "status": "added",
                    "support": rule["groups_with_material"],
                    "need_id": needs[-1]["need_id"],
                }
            )

    def specialize(self, needs, source):
        """Исторический цоколь влияет на поиск. Параметры, заданные в обращении, важнее."""
        changes = []
        if re.search(
            r"(?<!\w)(?:[еeтt]|g[uхx]?)[ -]?\d|цокол|линейн|люминесцент|галоген|накаливан",
            source,
            re.IGNORECASE,
        ):
            return changes
        for need in needs:
            profile = self.lamp_bases.get(need["work_id"])
            if (not profile or need.get("product") != "lamp" or
                    set(need.get("required_specs", {})) - {"технология"}):
                continue
            base = profile["base"]
            if (need.get("linear_lamp") and base != "g13") or base not in {
                "g13",
                "e27",
                "e14",
            }:
                continue
            changes.append(
                {"need_id": need["need_id"], "query_before": need["query"], **profile}
            )
            need.setdefault("required_specs", {})["цоколь"] = base
            need["query"] = "лампа " + need.get("required_specs", {}).get("технология", "светодиодная") + " " + base.upper()
            need["planning_assumption"] = (
                f"Цоколь {base.upper()} по {profile['support']} из {profile['groups']} групп с известным цоколем"
            )
        return changes
