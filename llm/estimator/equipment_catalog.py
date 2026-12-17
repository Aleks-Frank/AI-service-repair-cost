"""Справочник техники. Базовый тариф за один выезд задаёт владелец, переопределение в .env."""

EQUIPMENT_CATALOG = {
    "aerial_platform": {
        "resource_type": "machinery",
        "name": "Автовышка",
        "technical_name": "Автогидроподъёмник (АГП) с рабочей платформой",
        "tariff_rub": 9000.0,
        "unit": "шт",
        "match": r"авто[ -]*вышк|автогидроподъ|\bагп\b",
    },
}

AERIAL_PLATFORM = EQUIPMENT_CATALOG["aerial_platform"]
