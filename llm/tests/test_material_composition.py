"""Тесты извлечения материалов из состава работы ПЗР (llm/estimator/material_composition.py)."""

from llm.estimator.material_composition import add_composition_needs, composition_items


def test_items_from_install_phrases_only():
    """Берутся предметы из фраз установки; снятие, место работы и прилагательные — нет."""
    assert composition_items("1. Зачистка места заделки.\n2. Установка эластичной накладки с закреплением хомутом.") \
        == ["эластичной накладки", "хомутом"]
    assert composition_items("1. Снятие светильника.\n2. Установка нового светильника.") == ["светильника"]
    assert composition_items("1. Смена ламп в светильниках наружного освещения.") == ["ламп"]
    assert composition_items("1. Установка муфтовой арматуры на резьбе.") == []
    assert composition_items("1. Прокладка трубопроводов с креплением хомутов.") == ["хомутов"]
    assert composition_items("") == []


def test_needs_added_without_duplicates():
    """Потребность добавляется, если похожего запроса у работы ещё нет; одиночное слово — с контекстом работы."""
    works = [{"work_id": "2-152", "finding_id": "f1", "name": "Временная заделка свищей", "unit": "шт", "quantity": "1"},
             {"work_id": "2-243", "finding_id": "f2", "name": "Установка крышки на коробке кабельной", "unit": "шт",
              "quantity": "1"}]
    needs = [{"need_id": "m1", "finding_id": "f1", "work_id": "2-152", "query": "хомут ремонтный для трубы"}]
    added = add_composition_needs(needs, works, {"2-152": "Установка эластичной накладки с закреплением хомутом.",
                                                 "2-243": "1. Установка крышки"})
    assert [n["query"] for n in added] == ["эластичной накладки", "крышки Установка крышки на коробке кабельной"]
    assert all(n["reason"] == "состав работы ПЗР" for n in added) and len(needs) == 3
