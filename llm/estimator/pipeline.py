"""Конвейер «фото + описание -> черновик сметы» (LLM + RAG).

    фото, описание
        │
        ▼  этап 1 — LLM (llm_service): что видно на фото, дефекты и поисковые запросы
    Observations
        │
        ▼  RAG (ml_service + pzr-db): по запросам каждого дефекта — расценки-кандидаты с ценами
    candidates
        │
        ▼  этап 2 — LLM: выбрать работы ТОЛЬКО из кандидатов, указать объём с доказательством
    Selection
        │
        ▼  код: проверка кодов и объёмов, стоимость = объём × цена из БД
    работы сметы
        │
        ▼  этап «Материалы» (если передан поиск по прайсам): потребности из ответа этапа 2 ->
        │  RAG по прайсам -> LLM выбирает товар -> код подбирает самого дешёвого поставщика
    смета (черновик): работы + материалы
"""

import io
import logging
import math
import re
from decimal import Decimal

from PIL import Image, ImageOps

from rag.history import Suggestion
from rag.ml_client import MLServiceError
from rag.repair_context import HeatEvidence, local_heat_loss
from rag.retriever import HybridRetriever, MaterialRetriever
from llm.estimator.candidates import (
    FALLBACK_STATUSES, UNIVERSAL_WORK_ID, _candidate, add_universal_works, catalog_matches, find_candidates,
    finding_score,
)
from llm.estimator.compatibility import (
    action_of, excluded_lamp_change, explicit_action, material_conflict, model_mismatches, work_conflicts,
)
from llm.estimator.equipment import _OUTDOOR, access_review, equipment_requirements, price_equipment
from llm.estimator.draft import DraftUnavailable, complete_draft, interrupted_case
from llm.estimator.estimate import attach_materials, make_estimate
from llm.estimator.llm_client import InputTooLong, LLMServiceClient, LLMServiceError, track_tokens
from llm.estimator.materials import collect_needs, price_materials
from llm.estimator.lamp_defaults import apply_linear_lamp_default
from llm.estimator.material_checklist import add_checklist_needs
from llm.estimator.material_composition import add_composition_needs
from llm.estimator.material_history import MaterialHistory
from llm.estimator.plan_history import estimate_volumes
from llm.estimator.repair_scope import check_low_cost
from llm.estimator.work_bundles import complete_bundle, missing_door_task
from llm.estimator.repair_plan import has_repair, reconsider
from llm.estimator.product_needs import normalize_products
from llm.estimator.scope_review import (
    lighting_conversion,
    decision_hint, explicit_title, metal_door_paint, prioritized_review, refocus_flood, unresolved_scope,
    unsupported_procedure,
)
from llm.estimator.material_validation import attach_validation, validate_lines
from llm.estimator.replacement import replacement_kind, replacement_options
from llm.estimator.prompts import (
    DEFECT_MATERIALS_PROMPT, OBSERVATION_PROMPT, SELECTION_PROMPT, TEXT_OBSERVATION_PROMPT,
)
from llm.estimator.schemas import DefectMaterials, Finding, Observations, Selection

logger = logging.getLogger(__name__)

MAX_DESCRIPTION_CHARS = 4000


def post_rerank_neighbors(selection: Selection, candidates: list[dict], finding_id: str, threshold: float = 0.10) -> None:
    """Пересматривает выбор, если в ТОП-3 есть кандидат с score в пределах threshold от выбранного.

    Логика:
    - Если выбранная работа имеет score, и в ТОП-3 есть работа с score ≥ (selected_score - threshold)
    - То рассматриваем её как потенциально более подходящую (логируем для анализа)

    Принимает:
        selection: Объект Selection с works и alternatives
        candidates: Список кандидатов работ с retrieval_score
        finding_id: ID дефекта для фильтрации
        threshold: Порог разницы score (по умолчанию 0.10 = 10%)

    Возвращает: None (модифицирует selection in-place при необходимости)
    """
    finding_candidates = [c for c in candidates if finding_id in c.get("finding_ids", [])]
    if not finding_candidates:
        return

    finding_candidates.sort(key=lambda c: finding_score(c, finding_id), reverse=True)
    top3 = finding_candidates[:3]

    for i, choice in enumerate(list(selection.works)):
        if choice.finding_id != finding_id:
            continue

        # Находим score выбранной работы
        selected_score = None
        for cand in finding_candidates:
            if cand["work_id"] == choice.work_id:
                selected_score = finding_score(cand, finding_id)
                break

        if selected_score is None:
            # Выбранная работа не из кандидатов (например, 1-282 fallback)
            continue

        # Проверяем ТОП-3 на близкие score
        for rank, neighbor in enumerate(top3, start=1):
            if neighbor["work_id"] == choice.work_id:
                continue  # Это та же работа

            neighbor_score = finding_score(neighbor, finding_id)
            score_diff = selected_score - neighbor_score

            if 0 <= score_diff <= threshold:
                # Сосед близок по score (в пределах threshold)
                logger.warning(
                    "post_rerank_neighbors: выбран %s (score=%.4f), но сосед %s (score=%.4f, rank=%d) близок (diff=%.4f ≤ %.2f) для %s",
                    choice.work_id, selected_score, neighbor["work_id"], neighbor_score, rank, score_diff, threshold, finding_id
                )
                # Пока только логируем, не заменяем автоматически
                # В будущем можно добавить LLM-переоценку между этими двумя


class EmptySelection(ValueError):
    """Модель не дала решения по дефекту: нет ни работ, ни объяснения в unmatched_works."""


class InvalidSelection(ValueError):
    """Модель назвала work_id не из кандидатов дефекта или чужой finding_id."""


# Какой ошибке проверки какое состояние дефекта соответствует (см. candidates.FALLBACK_STATUSES).
_ERROR_STATUSES = ((EmptySelection, "model_empty"), (InvalidSelection, "invalid_selection"))
_STATUS_WARNINGS = {
    "model_empty": "модель не дала решения (ни работы, ни причины отказа)",
    "invalid_selection": "модель назвала работы не из кандидатов",
    "llm_error": "модель вернула некорректный ответ",
}
# Смысловая группа состояния дефекта (поле resolution в finding_details):
#   matched — работа выбрана и не противоречит операции (при неясной операции — наиболее вероятный
#       вариант: плановая калькуляция строится до осмотра, расхождение плана и факта — норма процесса);
#   retrieval_unresolved — операция известна, но среди найденных кандидатов подходящей нет. Это НЕ
#       доказывает, что расценки нет во всём ПЗР (поиск видел только верх выдачи);
#   no_catalog_match_confirmed — отсутствие расценки подтвердил сметчик (автоматически не ставится);
#   error — техническая ошибка модели, не решение по существу.
RESOLUTIONS = {
    "matched": "matched",
    "needs_review": "retrieval_unresolved",
    "no_candidates": "retrieval_unresolved",
    "model_unmatched": "retrieval_unresolved",
    "compatibility_rejected": "retrieval_unresolved",
    "model_empty": "error",
    "invalid_selection": "error",
    "llm_error": "error",
}
MAX_INSPECTION_CHARS = 2000


def normalize_operation(finding: Finding, own_text: str, inspection: str) -> None:
    """Сверяет статус операции, который дала модель, с текстом заявки и осмотра.

    «confirmed» без осмотра и без слова-действия в тексте дефекта понижается до «inferred»: модель
    не может подтвердить операцию, которую никто не назвал. Для «unknown» без вопросов добавляются
    вопросы по умолчанию (что менять, количество; для наружных/высотных объектов — способ доступа).

    Принимает:
        finding — дефект этапа 1 (изменяется на месте);
        own_text — текст, относящийся к дефекту (описание заявки, если дефект один, + сам дефект);
        inspection — текст осмотра мастера.
    Возвращает: ничего.
    """
    if not finding.operation.strip():
        finding.operation_status = "unknown"
    elif finding.operation_status == "confirmed" and not inspection.strip() and not explicit_action(own_text):
        finding.operation_status = "inferred"
    # Несколько гипотез проверки по симптому не определяют оплачиваемую операцию.
    if (finding.operation_status == "inferred" and finding.possible_operations
            and re.search(r"\b(?:или|провер\w*|диагност\w*)\b", finding.operation, re.I)):
        finding.operation_status = "unknown"
    if finding.operation_status == "unknown" and not finding.questions:
        questions = ["Какую операцию выполнить (что именно заменить или отремонтировать)?",
                     "Сколько изделий требует работы?"]
        if finding.environment == "outdoor" or access_review(own_text) or _OUTDOOR.search(own_text):
            questions.append("Высота и способ доступа (лестница или автовышка)?")
        finding.questions = questions


def prepare_image(data: bytes, max_pixels: int) -> bytes:
    """Готовит фото к отправке в модель: поворот по EXIF, RGB, уменьшение до max_pixels, JPEG.

    Уменьшение сокращает число токенов изображения и расход видеопамяти; при этом
    очень мелкие дефекты могут стать хуже видны — это осознанный компромисс прототипа.

    Принимает: data — байты исходного файла (JPEG/PNG/WebP); max_pixels — предел пикселей.
    Возвращает: байты JPEG.
    """
    with Image.open(io.BytesIO(data)) as source:
        if source.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Поддерживаются JPEG, PNG и WebP.")
        # exif_transpose поворачивает снимок телефона так, как его видел пользователь.
        image = ImageOps.exif_transpose(source).convert("RGB")
    # Коэффициент масштаба по площади: sqrt(лимит / текущие пиксели).
    scale = min(1.0, math.sqrt(max_pixels / (image.width * image.height)))
    if scale < 1:
        image = image.resize((max(32, int(image.width * scale)), max(32, int(image.height * scale))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _apply_history(result, trace, source, history, retriever):
    if history is None:
        return
    estimate_volumes(result, trace, source, history.volumes, history.location_profile)
    if any(w["work_id"] == a for w in result["works"] for a, _ in history.bundles):
        complete_bundle(result, trace, source, {r.code: r for r in retriever.work_catalog()}, history.bundles)


@track_tokens
def analyze_priced_case(images, description, llm, retriever, per_finding=6, observation_max_tokens=1500,
                        selection_max_tokens=3000, material_retriever=None, material_candidates=5,
                        material_selection_max_tokens=1500, search_by_description=False, *, inspection="",
                        history_hits=None, material_history=None, **kwargs):
    """Граница CLI, валидации и API. Внутренний analyze_case сохраняет исходный выбор для диагностики."""
    try:
        result, trace = analyze_case(
            images, description, llm, retriever, per_finding, observation_max_tokens, selection_max_tokens,
            material_retriever, material_candidates, material_selection_max_tokens, search_by_description,
            inspection=inspection, history_hits=history_hits, material_history=material_history,
            preserve_works=True, **kwargs,
        )
    except (LLMServiceError, InputTooLong, MLServiceError) as error:
        cause = "invalid_response" if isinstance(error.__cause__, (ValueError, TypeError)) else type(error).__name__
        result, trace = interrupted_case(description, len(images), inspection, cause)
        trace["failed_answers"] = getattr(error, "attempts", [])
        try:
            complete_draft(result, trace, description, retriever.work_catalog(),
                           inspection=inspection, history_hits=history_hits)
        except DraftUnavailable:
            raise error from None
        _apply_history(result, trace, inspection or description, material_history, retriever)
        # Даже при ошибке первичного JSON цена работ и потребность в товарах считаются по ПЗР.
        _finish_plan(result, trace, Selection.model_validate(trace["selection"]),
                     Observations.model_validate(trace["observations"]), [], {}, description, inspection, images, llm,
                     material_retriever, material_candidates, material_selection_max_tokens,
                     material_history, True, kwargs.get("equipment_tariff_rub"), kwargs.get("equipment_tariff_unit", "шт"))
    if not has_repair(result) and not any(w.get("fallback_reason") and w["work_id"] == UNIVERSAL_WORK_ID for w in result.get("works", ())):
        raise DraftUnavailable("Нет объекта ремонта в исходных данных", trace=trace)
    if result.get("draft_basis"):
        result["provisional_total_rub"] = result["total_rub"]
    return result, trace


def analyze_case(
    images: list[bytes],
    description: str,
    llm: LLMServiceClient,
    retriever: HybridRetriever,
    per_finding: int = 6,
    observation_max_tokens: int = 1500,
    selection_max_tokens: int = 3000,
    material_retriever: MaterialRetriever | None = None,
    material_candidates: int = 5,
    material_selection_max_tokens: int = 1500,
    search_by_description: bool = False,
    observations: Observations | None = None,
    inspection: str = "",
    linear_lamp_default: bool = False,
    equipment_tariff_rub: float | None = None,
    equipment_tariff_unit: str = "шт",
    use_pool_reranking: bool = True,
    history_hits: list[Suggestion] | None = None,
    history_slots: int = 0,
    material_history: MaterialHistory | None = None,
    heat_evidence: HeatEvidence | None = None,
    preserve_works: bool = False,
    use_hyde: bool = True,
    use_synonyms: bool = True,
) -> tuple[dict, dict]:
    """Составляет черновик сметы по фотографиям одной заявки и необязательному описанию.

    Принимает:
        images — 0–4 подготовленных фото (байты JPEG, см. prepare_image);
        description — описание заявки (обязательно, если фото нет);
        llm — клиент LLM-сервиса;
        retriever — гибридный поиск RAG-модуля;
        per_finding — сколько кандидатов RAG брать на один дефект;
        observation_max_tokens, selection_max_tokens — лимиты длины ответа модели на этапах 1 и 2;
        material_retriever — поиск по прайсам поставщиков; None — смета только по работам;
        material_candidates — сколько товаров-кандидатов показывать модели на потребность;
        material_selection_max_tokens — лимит ответа модели при выборе товаров;
        history_hits — дополнительные кандидаты из похожих заявок для общего отбора;
        history_slots — сколько мест сохранить для истории при одном дефекте;
        heat_evidence — частота удаления воздуха в группах истории, только для вопросов сметчику;
        material_history — проверенные зависимости для дополнения потребностей после выбора работ;
        preserve_works — сохранять выбранные работы при сбое сервиса подбора материалов;
        search_by_description — искать работы и по исходному тексту заявки (ветка description);
        observations — готовый результат этапа 1 (например, из сохранённого trace.json): этап 1
            не выполняется. Нужно для экспериментов, где варианты сравниваются на одинаковом входе.
        inspection — запись осмотра мастера (до ремонта): операция, количество, характеристики, доступ.
        linear_lamp_default — правило «T8/G13 по умолчанию в местах общего пользования» (lamp_defaults);
        equipment_tariff_rub, equipment_tariff_unit — тариф автовышки (None — техника не оценивается).
            Важнее догадки по фото; "" — осмотра нет (предварительный проект по первичной заявке).
    Возвращает: кортеж (смета, трассировка всех этапов — для разбора ошибок).
    """
    description = description.strip()
    inspection = (inspection or "").strip()
    if len(inspection) > MAX_INSPECTION_CHARS:
        raise ValueError(f"Запись осмотра длиннее {MAX_INSPECTION_CHARS} символов.")
    if len(images) > 4:
        raise ValueError("Не больше 4 фотографий одной заявки.")
    if not images and not description:
        raise ValueError("Нужно хотя бы одно фото или описание заявки.")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise ValueError(f"Описание длиннее {MAX_DESCRIPTION_CHARS} символов.")

    def validate_observations(value: Observations) -> None:
        """Проверяет, что модель ссылается только на существующие номера фото."""
        if not images:
            value.image_relation = "unknown"
        for finding in value.findings:
            if not images:
                # Без фото модель по привычке пишет [1]; это не ошибка по существу — просто обнуляем.
                finding.image_numbers = []
                if finding.quantity_source == "photo_count":
                    finding.quantity, finding.quantity_source, finding.quantity_evidence = 1, "unknown", ""
                continue
            if any(n < 1 or n > len(images) for n in finding.image_numbers):
                raise ValueError("Номера изображений выходят за пределы загруженных фото.")

    # --- Этап 1. Анализ фотографий. ---
    if observations is None:
        logger.info("1/4 · Анализ заявки…")
        observations, observation_raw = llm.ask_json(
            OBSERVATION_PROMPT if images else TEXT_OBSERVATION_PROMPT,
            {"description": description or None, "inspection": inspection or None}, images,
            Observations, validate_observations, max_new_tokens=observation_max_tokens,
        )
    else:
        # Готовые наблюдения (эксперимент): копия, чтобы не менять объект вызывающего кода.
        observations, observation_raw = observations.model_copy(deep=True), ["(из сохранённой трассировки)"]
        validate_observations(observations)
    trace: dict = {"observations": observations.model_dump(), "raw_observations": observation_raw,
                   "observation_mode": "images" if images else "text",
                   "inspection": inspection or None}
    if not observations.findings and description:
        # Модель иногда возвращает пустой список дефектов, хотя описание называет неисправность
        # («не светит лампа»). Тогда вся заявка — один дефект, поиск идёт по её тексту.
        observations.findings = [Finding(
            finding_id="f1",
            object_name="по описанию заявки",
            visible_issue=description[:700],
            operation_status="unknown",
            image_numbers=list(range(1, len(images) + 1)),
            search_queries=[description[:200]],
        )]
        trace.update(findings_from_description=True)
    if not observations.findings:
        empty = Selection(works=[], alternatives=[], unmatched_works=[], assumptions=[])
        trace.update(candidates=[], selection=empty.model_dump(), raw_selection=[])
        return make_estimate(empty, observations, [], description, len(images), inspection), trace
    if preserve_works and not inspection and (extra := missing_door_task(description, observations.findings)):
        trace["door_task_added"] = extra.finding_id
        observations.findings.append(extra)
    single = len(observations.findings) == 1
    if single and images and not inspection:
        original = observations.findings[0]
        focused = refocus_flood(original, description)
        if focused is not original:
            trace["prior_observations"] = observations.model_dump()
            observations = observations.model_copy(update={"findings": [focused], "summary": description[:1500]})
    own_texts = {
        # Текст заявки общий: при нескольких дефектах он не переносит признаки на соседний дефект.
        f.finding_id: f"{description if single else ''} {inspection} {f.object_name} {f.visible_issue}"
        for f in observations.findings
    }
    for finding in observations.findings:
        normalize_operation(finding, own_texts[finding.finding_id], inspection)
    trace["observations"] = observations.model_dump()

    # --- Этап 2. Кандидаты из RAG и выбор работ моделью — отдельным вызовом на каждый дефект. ---
    # Короткий вход (один дефект, его кандидаты и его фото) модель 8B обрабатывает заметно
    # надёжнее, чем всю заявку сразу: на длинном входе она часто возвращает пустой список работ.
    logger.info("2/4 · Поиск расценок в RAG (по %s на дефект) и выбор работ…", per_finding)
    retrieval_log: dict[str, dict] = {}
    candidates = find_candidates(retriever, observations, per_finding=per_finding, log=retrieval_log,
                                 description=description if search_by_description else None,
                                 use_pool_reranking=use_pool_reranking, llm=llm,
                                 use_hyde=use_hyde, use_synonyms=use_synonyms, history_hits=history_hits, history_slots=history_slots)
    parts: list[Selection] = []
    selection_raw: list[str] = []
    statuses: dict[str, dict] = {}
    names = {c["work_id"]: c["name"] for c in candidates}
    rejected: list[dict] = []
    catalog = None

    def register(options, fid):
        for option in options:
            code = option["work_id"]
            existing = next((c for c in candidates if c["work_id"] == code), None)
            if existing is None:
                candidates.append(option)
                names[code] = option["name"]
            elif fid not in existing["finding_ids"]:
                existing["finding_ids"].append(fid)

    for number, finding in enumerate(observations.findings, start=1):
        # Неясная операция (operation_status = unknown) не останавливает выбор: плановая калькуляция
        # делается по заявке и фото до осмотра, поэтому модель берёт наиболее вероятный вариант
        # (operation этапа 1), а остальные варианты и вопросы остаются в finding_details.
        logger.info("2/4 · Выбор работ: дефект %s из %s…", number, len(observations.findings))
        options = candidates
        first = None
        unrelated = retrieval_log[finding.finding_id].get("history_unrelated", [])
        history_support = {hit.code: hit.support for hit in history_hits or [] if hit.code not in unrelated} if single else {}
        source = (inspection or description) if single else ""
        procedure_source = description_for_finding(inspection or description, finding, len(observations.findings))
        scope = unresolved_scope(finding, source, shared_description=(inspection or description) if images and not single else "")
        # Проверяем независимые группы аналогов до выбора. Не превращаем план в подтверждённый диагноз.
        heat_plan = None
        if (preserve_works and single and not inspection and heat_evidence and heat_evidence.recommend
                and local_heat_loss(source) and finding.environment != "outdoor"):
            if catalog is None:
                catalog = retriever.work_catalog()
            heat_plan = next((r for r in catalog if r.code == "2-190" and r.unit == "стояк"
                              and r.unit_price and r.unit_price > 0
                              and r.name.lower().startswith("удаление воздуха из системы теплоснабжения")), None)
            if heat_plan:
                fid = finding.finding_id
                options = [{**_candidate(heat_plan, 0), "finding_ids": [fid]}]
                register(options, fid)
                retrieval_log[fid]["planning_evidence"] = {
                    "code": heat_plan.code, "groups": heat_evidence.groups, "support": heat_evidence.supporting,
                }
        exact_title = explicit_title(source)
        paint_title = metal_door_paint(source, finding.object_name, finding.visible_issue) if not exact_title else None
        if exact_title or paint_title:
            if catalog is None:
                catalog = retriever.work_catalog()
            focused = [{**_candidate(rate, 0), "finding_ids": [finding.finding_id]} for rate in catalog
                       if rate.code != UNIVERSAL_WORK_ID and rate.unit_price and rate.unit_price > 0
                       and re.search(exact_title or paint_title, rate.name, re.I)
                       and (not paint_title or rate.unit == "м2")
                       and not work_conflicts(source, finding.environment, rate.name)]
            if len(focused) == 1:
                options = focused
                register(options, finding.finding_id)
                key = "explicit_work" if exact_title else "surface_match"
                retrieval_log[finding.finding_id][key] = options[0]["work_id"]
        focused_work = bool({"explicit_work", "surface_match"} & retrieval_log[finding.finding_id].keys())
        denied = {c["work_id"] for c in options if finding.finding_id in c["finding_ids"]
                  and excluded_lamp_change(source, c["name"])}
        if denied:
            options = [c for c in options if c["work_id"] not in denied]
            retrieval_log[finding.finding_id]["excluded_by_description"] = sorted(denied)
        kind = None if focused_work or heat_plan else replacement_kind(finding, source)
        replacement = None
        if kind and (kind not in {"fixture", "exact"} or action_of(source) == "replacement" or any(
                finding.finding_id in c["finding_ids"] and action_of(c["name"]) in {"removal", "installation"}
                for c in options)):
            if catalog is None:
                catalog = retriever.work_catalog()
            replacement = replacement_options(kind, finding, source, catalog)
        if replacement:
            codes = [rate.code for rate in replacement.rates]
            retrieval_log[finding.finding_id]["replacement_mode"] = replacement.mode
            if replacement.mode == "review" or len(codes) > per_finding:
                statuses[finding.finding_id] = {
                    "status": "needs_review", "catalog_matches": codes, "prompt_candidates": [],
                    "review_reason": "valve_conditions" if kind == "valve" else "replacement_conditions",
                }
                continue
            options = [{**_candidate(rate, 0), "finding_ids": [finding.finding_id]}
                       for rate in replacement.rates]
            register(options, finding.finding_id)
        explicit_source = ("explicit_work" in retrieval_log[finding.finding_id]
                           or (replacement is not None and action_of(source) == "replacement"))
        for attempt in range(2):
            blocked = []
            part, raw, state = select_for_finding(finding, observations, options, description, images, llm,
                                                  selection_max_tokens, inspection, history_support=history_support,
                                                  retry=first is not None, explicit_source=explicit_source)
            if heat_plan:
                state["planning_basis"] = retrieval_log[finding.finding_id]["planning_evidence"]
            if attempt == 0 and not replacement:
                post_rerank_neighbors(part, options, finding.finding_id, threshold=0.10)
            # Код проверяет явные противоречия «операция дефекта — расценка» и отметки модели «no».
            dropped = []
            conversion = lighting_conversion(procedure_source, history_support) if finding.environment != "outdoor" else None
            if any(w.work_id == "2-228" for w in part.works):
                state["lighting_conversion"] = conversion or "unsupported"
            for bucket in (part.works, part.alternatives):
                for choice in list(bucket):
                    operation = source if explicit_source else finding.operation
                    is_conversion = (choice.work_id == "2-228" and
                                     names.get(choice.work_id, "").lower().startswith("модернизация люминесцентного"))
                    if is_conversion and conversion and finding.environment != "outdoor":
                        operation = "Модернизация люминесцентного светильника"
                    reasons = work_conflicts(operation, finding.environment, names.get(choice.work_id, ""))
                    if is_conversion and bucket is part.works and not conversion:
                        reasons.append("Нет достаточных оснований для переоборудования")
                        blocked.append({"work_id": choice.work_id, "reason": reasons[-1]})
                    if is_conversion and conversion == "possible" and bucket is part.works and (
                            choice.operation_match != "yes" or choice.object_match != "yes"
                            or any(w.work_id in {"2-218", "2-219", "2-220"} for w in part.works)):
                        reasons.append("Для гипотезы о переоборудовании требуется однозначный выбор объекта и операции")
                    reason = unsupported_procedure(procedure_source, names.get(choice.work_id, ""))
                    if heat_plan and choice.work_id == heat_plan.code and reason and reason.startswith("По отсутствию"):
                        reason = None
                    if reason:
                        blocked.append({"work_id": choice.work_id, "reason": reason})
                        reasons.append(reason)
                    reasons += [f"модель отметила несоответствие: {axis}" for axis in model_mismatches(choice)]
                    if reasons:
                        bucket.remove(choice)
                        dropped.append({**choice.model_dump(), "rejection_reasons": reasons})
            if any(w.work_id == "2-228" for w in part.works):
                for other in part.works.copy():
                    if other.work_id in {"2-218", "2-219", "2-220"}:
                        part.works.remove(other)
                        dropped.append({**other.model_dump(), "rejection_reasons": ["Лампа учтена в модернизации"]})
                if conversion in {"history", "possible"}:
                    part.assumptions.append("Переоборудование светильника под LED предполагается по аналогам.")
                if conversion == "technology":
                    part.assumptions.append("При переходе на LED предполагается переделка светильника.")
            if dropped:
                rejected += dropped
                state["compatibility_rejected"] = [{"work_id": d["work_id"], "reasons": d["rejection_reasons"]}
                                                   for d in dropped]
                if state["status"] == "matched" and not part.works and not part.alternatives:
                    state["status"] = "compatibility_rejected"
            if blocked:
                state["unsupported_procedures"] = blocked
            if replacement:
                state["catalog_matches"] = codes
                chosen = {w.work_id for w in part.works}
                complete = (chosen == set(codes) if replacement.mode == "pair" else len(chosen) == 1)
                if not complete and state["status"] in FALLBACK_STATUSES | {"matched"}:
                    state["selection_status"] = state["status"]
                    state["status"] = "needs_review"
                    state["review_reason"] = "replacement_conditions"
                    part.works.clear()
                    part.alternatives.clear()
                break
            # «Проверить причину» ещё не определяет, какую процедуру оплачивать.
            # При конкретной предполагаемой операции (например, смене лампы)
            # прежний режим предварительной сметы сохраняется.
            if (not heat_plan and (part.works or part.alternatives) and finding.operation_status == "unknown"
                    and re.search(r"\b(?:провер\w*|диагност\w*)\b", finding.operation, re.I)
                    and not explicit_action(f"{source} {finding.operation}")):
                state["review_reason"] = "diagnosis_only"
                state["proposed_works"] = [choice.model_dump() for choice in [*part.works, *part.alternatives]]
                state["status"] = "needs_review"
                part.works.clear()
                part.alternatives.clear()
            if heat_plan and not part.works:
                state.update(selection_status=state["status"], status="needs_review",
                             catalog_matches=[heat_plan.code], review_reason="plan_from_analogues")
                part.alternatives.clear()
                break
            if first is not None:
                # Только одна дополнительная попытка. Повторный отказ не даёт права начислить час.
                state["initial_selection"] = first
                state["catalog_matches"] = first["catalog_matches"]
                if state["status"] in FALLBACK_STATUSES:
                    state["status"] = "needs_review"
                break
            if state["status"] not in FALLBACK_STATUSES:
                break
            if catalog is None:
                catalog = retriever.work_catalog()
            # Общий текст при нескольких дефектах может описывать соседнюю работу.
            matches = catalog_matches(finding, catalog, source)
            if focused_work:
                matches = options
            matches = [c for c in matches if not unsupported_procedure(procedure_source, c["name"])]
            state["catalog_matches"] = [c["work_id"] for c in matches]
            if not matches:
                # Отказ при неизвестной операции не подтверждает отсутствие расценки.
                if finding.operation_status == "unknown" or denied or scope or blocked:
                    state["review_reason"] = "operation_unknown"
                    state["selection_status"] = state["status"]
                    state["status"] = "needs_review"
                break
            options = [c for c in matches if Decimal(c["unit_price_rub"]) > 0][:per_finding]
            shown = {c["work_id"] for c in state["prompt_candidates"]}
            if not options or shown == {c["work_id"] for c in options}:
                state["status"] = "needs_review"
                break
            first = state
            selection_raw += raw
            register(options, finding.finding_id)
        if state["status"] == "needs_review" and scope:
            if catalog is None:
                catalog = retriever.work_catalog()
            state["scope_review"] = prioritized_review(
                scope, source, catalog, heat_evidence if not inspection else None, per_finding)
            state["scope_review"]["options"] = [
                o for o in state["scope_review"]["options"] if not excluded_lamp_change(source, o["name"])]
        parts.append(part)
        selection_raw += raw
        statuses[finding.finding_id] = state
    # Не возвращаем отвергнутую гипотезу в карточку дефекта и проверку материалов.
    # Первоначальный разбор остаётся отдельно в trace.observations.
    if single and parts and parts[0].works:
        original = observations.findings[0]
        state = statuses[original.finding_id]
        if state.get("operation_source") and state["status"] == "matched":
            operation = " + ".join(names[w.work_id] for w in parts[0].works)
            resolved = original.model_copy(update={
                "operation": operation[:200], "operation_status": "confirmed", "possible_operations": [],
            })
            observations = observations.model_copy(update={"findings": [resolved]})
    selection = Selection(
        works=[w for part in parts for w in part.works][:15],
        alternatives=[w for part in parts for w in part.alternatives][:10],
        unmatched_works=[t for part in parts for t in part.unmatched_works][:8],
        assumptions=list(dict.fromkeys(t for part in parts for t in part.assumptions))[:10],
    )

    # --- Этап 3. Сопоставление «работ без расценки», проверка и расчёт. ---
    logger.info("3/4 · Проверка кодов, объёмов и расчёт стоимости…")
    trace.update(candidates=candidates, raw_selection=selection_raw, selection_model=selection.model_dump())
    trace.update(selection=selection.model_dump())
    # Правило владельца (под флагом): в МОП при неизвестном типе лампы — 2-220 вместо 2-218/2-219.
    if linear_lamp_default:
        trace["lamp_default"] = apply_linear_lamp_default(selection, observations, candidates, retriever,
                                                          description, inspection)
    added_notes = add_universal_works(selection, observations, candidates, retriever, statuses)
    trace.update(added_works={f"{finding_id} {work_id}": note for (finding_id, work_id), note in added_notes.items()})
    # По каждому дефекту: запросы, найденное до отбора, что показали модели, её ответы и итог.
    trace["findings"] = {
        finding_id: {**retrieval_log.get(finding_id, {}), **{k: v for k, v in state.items() if k != "raw"},
                     "raw_answers": state.get("raw", [])}
        for finding_id, state in statuses.items()
    }
    result = make_estimate(selection, observations, candidates, description, len(images), inspection)
    for line in result["works"]:
        if line["work_id"] == "2-228" and statuses[line["finding_id"]].get("lighting_conversion") in {
            "history", "possible", "technology",
        }:
            line.update(provisional=True, charged=False)
            result.update(requires_approval=True, calculation_complete_for_selected_works=False,
                          selected_works_total_rub=None)
        evidence = statuses[line["finding_id"]].get("planning_basis")
        if evidence and evidence["code"] == line["work_id"]:
            note = (f"Плановое удаление воздуха по аналогам ({evidence['support']} из {evidence['groups']} "
                    "групп с локальным отсутствием тепла). Причина предполагается.")
            line.update(provisional=True, charged=False, reason=note)
            result.update(draft_basis="history", requires_approval=True,
                          calculation_complete_for_selected_works=False, selected_works_total_rub=None)
            result["assumptions"].append(note)
            trace["draft"] = {"basis": "history", "codes": [line["work_id"]], "charged": False,
                              "prior_works": [], "evidence": evidence}
    for item in rejected:
        result["rejected_choices"].append(item)
        result["warnings"].append(f"Позиция {item['work_id']} отклонена для {item['finding_id']}: "
                                  f"{'; '.join(item['rejection_reasons'])}.")
    for line in result["works"]:
        if (line["finding_id"], line["work_id"]) in added_notes:
            line["note"] = added_notes[(line["finding_id"], line["work_id"])]
            line["fallback_reason"] = statuses[line["finding_id"]]["fallback_reason"]
    # Итоговое состояние каждого дефекта — машинно-читаемо (необязательное поле сметы).
    result["finding_statuses"] = {finding_id: state["status"] for finding_id, state in statuses.items()}
    # Структура ремонта и уровень достоверности по каждому дефекту (необязательное поле сметы).
    result["finding_details"] = {
        f.finding_id: {
            "status": statuses[f.finding_id]["status"],
            "resolution": RESOLUTIONS.get(statuses[f.finding_id]["status"], "error"),
            "object": f.object_name,
            "symptom": f.visible_issue,
            "operation": f.operation,
            "operation_status": f.operation_status,
            "possible_operations": f.possible_operations,
            "environment": f.environment,
            "questions": f.questions,
        }
        for f in observations.findings
    }
    for line in result["works"]:
        if line["quantity_status"] not in {"estimate", "needs_confirmation"}:
            continue
        detail = result["finding_details"][line["finding_id"]]
        question = f"Уточните объём по ПЗР {line['work_id']} в единицах «{line['unit']}»."
        detail.setdefault("quantity_review", []).append({
            "work_id": line["work_id"], "unit": line["unit"], "minimum_applied": line["minimum_applied"],
        })
        detail["questions"] = [*detail["questions"], question]
    for finding_id, state in statuses.items():
        if state["status"] == "needs_review":
            detail = result["finding_details"][finding_id]
            codes = state.get("catalog_matches", [])[:per_finding]
            if "catalog_matches" in state:
                detail["catalog_matches"] = codes
            if "review_reason" in state:
                detail["review_reason"] = state["review_reason"]
            if review := state.get("scope_review"):
                detail["scope_review"] = review
                detail["questions"] = list(dict.fromkeys([review["question"], *detail["questions"]]))
            if state.get("proposed_works"):
                proposed = list(dict.fromkeys(w["work_id"] for w in state["proposed_works"]))
                detail["proposed_codes"] = proposed
                question = f"уточните причину дефекта. Предложенные работы {', '.join(proposed)} не начислены"
            elif state.get("review_reason") == "valve_conditions":
                question = "уточните тип соединения и диаметр арматуры, проверьте состав замены"
                detail["questions"] = [*detail["questions"], question]
            elif review:
                question = review["question"].rstrip(".")
            elif codes:
                question = f"проверьте конкретные расценки ПЗР {', '.join(codes)}"
            else:
                question = "уточните операцию при осмотре и проверьте расценку ПЗР"
            result["warnings"].append(f"Для {finding_id} {question}. Работа 1-282 не начислена.")
        if state["status"] in _STATUS_WARNINGS:
            result["warnings"].append(
                f"Для {finding_id} {_STATUS_WARNINGS[state['status']]} — работа не назначена, нужна ручная проверка."
            )
    if preserve_works:
        votes = {hit.code: hit.support for hit in history_hits or []}
        if not has_repair(result) or (not inspection and reconsider(description.lower().replace("ё", "е"), result, votes)):
            if catalog is None:
                catalog = retriever.work_catalog()
            complete_draft(result, trace, description, catalog, inspection=inspection, history_hits=history_hits)
        _apply_history(result, trace, inspection or description, material_history, retriever)
    # Проверка доступа нужна и при нерешённом выборе ПЗР. Общий сигнал не привязываем к чужой работе.
    source = f"{description} {inspection}"
    for fid, detail in result["finding_details"].items():
        own = f"{detail['object']} {detail['symptom']}"
        access = access_review(source) if single else None
        access = access or access_review(own)
        if access:
            detail["access"] = access
            detail["questions"] = [*detail["questions"], access["question"]]
            result["warnings"].append(f"Для {fid} проверьте доступ. {access['question']}")
    if not single and access_review(source) and not any("access" in d for d in result["finding_details"].values()):
        result["warnings"].append("Уточните, к какой работе относится высотный доступ и как его обеспечить.")
    return _finish_plan(result, trace, selection, observations, candidates, names, description, inspection, images, llm,
                        material_retriever, material_candidates, material_selection_max_tokens, material_history,
                        preserve_works, equipment_tariff_rub, equipment_tariff_unit)


def _finish_plan(result, trace, selection, observations, candidates, names, description, inspection, images, llm,
                 material_retriever, material_candidates, material_selection_max_tokens, material_history,
                 preserve_works, equipment_tariff_rub, equipment_tariff_unit):
    single = len(observations.findings) <= 1
    findings_for_equipment = {f.finding_id: f.model_dump() for f in observations.findings}
    for line in result["works"]:
        if line.get("provisional"):
            findings_for_equipment.setdefault(line["finding_id"], {"object_name": line["name"]})
    # Отдельная тарификация после расчёта материалов.
    equipment, equipment_warnings = equipment_requirements(
        result["works"], findings_for_equipment, description, inspection,
    )
    if equipment:
        result["equipment_requirements"] = equipment
    result["warnings"] += equipment_warnings

    # --- Этап 4. Материалы для принятых работ и самый дешёвый поставщик. ---
    if material_retriever is not None:
        logger.info("4/4 · Подбор материалов и поставщиков…")
        # У «Ремонтных работ» нет состава — материалы модель определяет по самому дефекту.
        # Единственный источник: дефекты, которым 1-282 поставлена как fallback (statuses).
        fallback_findings = {w["finding_id"] for w in result["works"] if w["work_id"] == UNIVERSAL_WORK_ID}
        trace.update(raw_defect_materials=suggest_defect_materials(
            selection, observations, fallback_findings, description, images, llm, material_selection_max_tokens,
        ))
        trace["rejected_materials"] = drop_conflicting_materials(
            selection, observations, names, result["warnings"])
        needs = collect_needs(selection, result["works"])
        # Чек-лист (EXP-C6): обязательные материалы по виду работы, если модель их не запросила.
        trace["checklist_needs"] = add_checklist_needs(needs, result["works"])
        # Состав работы ПЗР (EXP-C9): что по составу ставится («с закреплением хомутом») — без модели.
        trace["composition_needs"] = add_composition_needs(
            needs, result["works"], {c["work_id"]: c.get("composition", "") for c in [*candidates, *result["works"]]})
        if material_history is not None:
            trace["material_history"] = {"sha256": material_history.sha256,
                                         "decisions": material_history.supplement(needs, result["works"], inspection or description)}
        trace["product_adjustments"] = normalize_products(
            needs, result["works"], (inspection or description) if single else "")
        if material_history is not None and single:
            trace["material_history"]["lamp_bases"] = material_history.specialize(needs, inspection or description)
        result["assumptions"].extend(n["planning_assumption"] for n in needs if "planning_assumption" in n)
        if preserve_works:
            result["material_requirements"] = [
                {k: n[k] for k in ("work_id", "finding_id", "query", "unit", "qty_per_work_unit", "work_quantity",
                                   "planning_assumption", "planned_need_qty") if k in n} for n in needs
            ]
        try:
            lines, not_found, material_trace = price_materials(
                needs, description, images, llm, material_retriever, material_candidates, material_selection_max_tokens,
            )
        except (LLMServiceError, MLServiceError, InputTooLong) as error:
            if not preserve_works:
                raise
            lines, not_found = [], []
            material_trace = {"material_needs": needs, "material_selection_error": type(error).__name__}
        trace.update(material_trace)
        # Проверка совместимости «материал — работа» (B2.1): меняет только список материалов.
        # В подтверждённую калькуляцию идут ALLOW; REVIEW — отдельной суммой; REJECT — исключены.
        sections = {c["work_id"]: c for c in candidates}
        findings = {f.finding_id: f for f in observations.findings}
        works_info = {
            (line["finding_id"], line["work_id"]): {
                "work_id": line["work_id"], "name": line["name"],
                "section": sections.get(line["work_id"], {}).get("section", line.get("section", "")),
                "composition": line.get("composition", ""),
                "finding_text": " ".join(filter(None, (
                    getattr(findings.get(line["finding_id"]), field, "") for field in
                    ("object_name", "visible_issue", "operation")))),
            }
            for line in result["works"]
        }
        allowed, review, rejected, validation_log = validate_lines(lines, works_info)
        trace["material_validation"] = validation_log
        attach_materials(result, allowed, not_found)
        attach_validation(result, lines, review, rejected, validation_log)
        if "material_selection_error" in material_trace:
            result["material_selection_error"] = material_trace["material_selection_error"]
            result["materials_priced"] = False
            result["warnings"].append("Не получен корректный выбор товаров. Материалы не включены в итог.")
    # Техника по тарифу владельца (если задан): подтверждённая — в итог, вероятная — в предварительный.
    if equipment_tariff_rub is not None:
        price_equipment(result, Decimal(str(equipment_tariff_rub)), equipment_tariff_unit)
    if preserve_works:
        check_low_cost(result, trace, material_history)
    return result, trace


def drop_conflicting_materials(selection: Selection, observations: Observations, names: dict[str, str],
                               warnings: list[str]) -> list[dict]:
    """Убирает материалы, противоречащие работе или операции (лампа при замене светильника и наоборот).

    Принимает:
        selection — выбор работ (изменяется на месте: materials у работ);
        observations — дефекты этапа 1 (операция);
        names — {work_id: наименование};
        warnings — предупреждения сметы (дополняются).
    Возвращает: список убранных материалов (для трассировки).
    """
    operations = {f.finding_id: f.operation for f in observations.findings}
    dropped: list[dict] = []
    for choice in selection.works:
        kept = []
        for material in choice.materials:
            reason = material_conflict(names.get(choice.work_id, ""), material.query,
                                       operations.get(choice.finding_id, ""))
            if reason:
                dropped.append({"finding_id": choice.finding_id, "work_id": choice.work_id,
                                "query": material.query, "reason": reason})
                warnings.append(f"Материал «{material.query}» ({choice.work_id}) не подбирается: {reason}.")
            else:
                kept.append(material)
        choice.materials = kept
    return dropped


def description_for_finding(description: str, finding: Finding, findings_count: int) -> str:
    """Фрагмент текста заявки, который относится к одному дефекту (EXP-C1, a07).

    Выбор работ идёт отдельно по каждому дефекту, но раньше в каждый вызов шёл весь текст заявки:
    при выборе работы для лампы модель читала и про заглушку на другом этаже и отвечала сразу про оба
    дефекта. Если дефектов несколько, текст делится на фразы и остаются те, где больше всего общих
    основ слов с объектом, проблемой и запросами дефекта. С одним дефектом текст не меняется.

    Принимает: description — текст заявки; finding — дефект этапа 1; findings_count — дефектов в заявке.
    Возвращает: фрагмент текста или весь текст, если разделить нельзя (одна фраза, нет совпадений).
    """
    if findings_count < 2 or not description:
        return description
    parts = [p.strip() for p in re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z0-9])|\n+", description) if p.strip()]
    if len(parts) < 2:
        return description

    def stems(text: str) -> set[str]:
        return {word[:5] for word in re.findall(r"[а-яё]{4,}", text.lower().replace("ё", "е"))}

    own = stems(" ".join([finding.object_name, finding.visible_issue, *finding.search_queries]))
    scores = [len(stems(part) & own) for part in parts]
    best = max(scores)
    if best == 0:
        return description
    return " ".join(part for part, score in zip(parts, scores) if score == best)


def _selection_validator(finding_id: str, allowed: set[str]):
    """Проверка ответа выбора работ для одного дефекта (передаётся в ask_json).

    Принимает: finding_id — текущий дефект; allowed — work_id его кандидатов (без 1-282).
    Возвращает: функцию check(selection), которая бросает InvalidSelection или EmptySelection.
    Текст ошибки уходит модели при повторном запросе — поэтому он описывает, как исправить ответ.
    """
    def check(selection: Selection) -> None:
        bad = [f"{choice.work_id} ({choice.finding_id})" for choice in [*selection.works, *selection.alternatives]
               if choice.finding_id != finding_id or choice.work_id not in allowed]
        if bad:
            raise InvalidSelection(
                f"Позиции не из CANDIDATES или не для {finding_id}: {', '.join(bad)}. "
                f"Допустимы только work_id {', '.join(sorted(allowed))} и finding_id {finding_id}."
            )
        if not selection.works and not selection.alternatives and not selection.unmatched_works:
            raise EmptySelection(
                f"Для {finding_id} нет решения. Либо добавь подходящую позицию из CANDIDATES в works, "
                "либо, если ни одна не подходит, напиши в unmatched_works, какая работа нужна и почему "
                "кандидаты не подходят."
            )
    return check


def select_for_finding(
    finding: Finding,
    observations: Observations,
    candidates: list[dict],
    description: str,
    images: list[bytes],
    llm: LLMServiceClient,
    max_new_tokens: int,
    inspection: str = "",
    *,
    history_support: dict[str, int] | None = None,
    retry: bool = False,
    explicit_source: bool = False,
) -> tuple[Selection, list[str], dict]:
    """Выбор работ моделью для одного дефекта: его кандидаты и только его фото.

    Фото дефекта в запросе нумеруются заново с 1; номера в ответе модели переводятся обратно
    в номера фото заявки. Если вход слишком длинный, число кандидатов сокращается до 4, затем до 3.
    Ответ проверяется (_selection_validator): работы — только из кандидатов этого дефекта, и решение
    обязательно — работа или объяснённый отказ. При ошибке модель получает её текст и отвечает
    ещё раз (механизм ask_json); вторая ошибка — состояние дефекта model_empty / invalid_selection /
    llm_error, без работ. Остальные дефекты заявки при этом считаются как обычно.
    Недоступность LLM-сервиса не скрывается: LLMServiceError пробрасывается, заявка завершается ошибкой.

    Принимает:
        finding — дефект из этапа 1;
        observations — весь результат этапа 1 (нужны summary и unknowns);
        candidates — кандидаты RAG по всем дефектам (с finding_ids);
        description — описание заявки;
        images — все фото заявки;
        llm — клиент LLM-сервиса;
        max_new_tokens — лимит длины ответа;
        inspection — запись осмотра мастера ("" — нет).
        history_support — число похожих заявок для показанных кодов, без исходных текстов и цен.
        explicit_source — операция уже определена по заявке или осмотру и полному ПЗР.
    Возвращает: кортеж (выбор по этому дефекту, сырые ответы модели, состояние для трассировки:
        {"status", "prompt_candidates", "error"?, "raw"}).
    """
    own = sorted((c for c in candidates if finding.finding_id in c["finding_ids"]),
                 key=lambda c: finding_score(c, finding.finding_id), reverse=True)
    empty = Selection(works=[], alternatives=[], unmatched_works=[], assumptions=[])
    if not own:
        unmatched = empty.model_copy(update={"unmatched_works": [f"{finding.object_name}: {finding.visible_issue}"]})
        return unmatched, [], {"status": "no_candidates", "prompt_candidates": []}

    # Только фото этого дефекта, с новой нумерацией 1..k.
    numbers = [n for n in finding.image_numbers if 1 <= n <= len(images)]
    local_finding = finding.model_copy(update={"image_numbers": list(range(1, len(numbers) + 1))})
    # Поисковые запросы и общий пересказ содержат гипотезы и сведения о других дефектах.
    if explicit_source:
        # При однозначном запросе второй пересказ способен подменить саму просьбу.
        # Исходный разбор сохраняется в trace, выбор опирается на описание, осмотр и фото.
        local_data = local_finding.model_dump(include={"finding_id", "image_numbers"})
    else:
        # Альтернативные гипотезы первого этапа не являются дополнительными поручениями.
        local_data = local_finding.model_dump(exclude={"search_queries", "questions", "possible_operations"})
        if finding.quantity_source in {"unknown", "inferred"}:
            for key in ("quantity", "quantity_evidence"):
                local_data.pop(key, None)
    local_observations = {"findings": [local_data]}
    for limit in sorted({len(own), 4, 3}, reverse=True):
        if limit > len(own):
            continue
        # Цены модели не показываем — их считает код.
        # finding_ids — только этот дефект, чтобы модель не привязывала работу к чужому.
        prompt_candidates = [{**{k: c[k] for k in ("work_id", "name", "composition", "unit")},
                              "finding_ids": [finding.finding_id]} for c in own[:limit]]
        for item in prompt_candidates:
            if history_support and item["work_id"] in history_support:
                item["history_support"] = history_support[item["work_id"]]
        own_text = description_for_finding(description, finding, len(observations.findings))
        payload = {"description": own_text or None, "inspection": inspection or None,
                   "observations": local_observations, "CANDIDATES": prompt_candidates}
        hint = decision_hint(inspection or own_text) if len(observations.findings) == 1 else None
        if any(c["work_id"] == "2-228" for c in prompt_candidates):
            basis = lighting_conversion(inspection or own_text, history_support or {}) if finding.environment != "outdoor" else None
            payload["lighting_check"] = (
                "Сравни смену лампы, замену корпуса и переделку под LED. Выбери одну технологию. "
                "У модернизации единица расчёта — лампа. " + {
                    "explicit": "Переоборудование указано в описании.",
                    "technology": "Есть признаки перехода с люминесцентных ламп на LED. Проверь необходимость переделки.",
                    "history": "По аналогам вероятно переоборудование. Отметь допущение.",
                    "possible": "В похожих случаях встречалась переделка. Сравни с обычной сменой по history_support. "
                                "При сомнениях оставь переделку в alternatives.",
                    None: "Переоборудование не подтверждено. Рассматривай его только в alternatives.",
                }[basis]
            )
        if explicit_source:
            hint = ("Заявка на предстоящие работы. Операция прямо названа в inspection или description. "
                    "Сопоставь по исходному тексту. Не требуй подтверждения выполнения или перечисления "
                    "всех подготовительных шагов из состава расценки. Спуск, сброс и удаление воздуха "
                    "обозначают одну операцию. Откачка воды насосом означает водоотлив.")
        if hint:
            payload["operation_check"] = hint
        if retry:
            payload["catalog_check"] = (
                "Это уточнённый список из полного ПЗР. Сравни каждую операцию с первичным текстом. "
                "Если совпадают действие, объект и условия, выбери код даже при неизвестном количестве. "
                "При отказе назови для каждого кода конкретное противоречие или недостающее условие."
            )
        validator = _selection_validator(finding.finding_id, {c["work_id"] for c in prompt_candidates})
        state = {"prompt_candidates": [{k: c[k] for k in ("work_id", "name", "history_support") if k in c}
                                       for c in prompt_candidates]}
        if hint:
            state["operation_check"] = hint
        if explicit_source:
            state["operation_source"] = "inspection" if inspection else "description"
        try:
            part, raw = llm.ask_json(SELECTION_PROMPT, payload, [images[n - 1] for n in numbers], Selection,
                                     validator, max_new_tokens=max_new_tokens)
        except InputTooLong:
            continue
        except LLMServiceError as error:
            cause = error.__cause__
            if not isinstance(cause, (ValueError, TypeError)):
                raise  # сервис недоступен или ответил ошибкой — это не решение модели по дефекту
            status = next((s for kind, s in _ERROR_STATUSES if isinstance(cause, kind)), "llm_error")
            logger.warning("Дефект %s: %s (%s)", finding.finding_id, status, cause)
            return empty, [], {**state, "status": status, "error": str(cause)[:500],
                               "raw": getattr(error, "attempts", [])}
        # Номера фото из ответа — обратно в номера фото заявки.
        for choice in [*part.works, *part.alternatives]:
            choice.image_numbers = [numbers[n - 1] for n in choice.image_numbers if 1 <= n <= len(numbers)]
        status = "matched" if part.works or part.alternatives else "model_unmatched"
        return part, raw, {**state, "status": status, "raw": raw, "unmatched_works": part.unmatched_works}
    raise LLMServiceError("Дефект слишком объёмный для модели даже с 3 кандидатами. Разделите заявку по участкам.")


def suggest_defect_materials(
    selection: Selection,
    observations: Observations,
    finding_ids: set[str],
    description: str,
    images: list[bytes],
    llm: LLMServiceClient,
    max_new_tokens: int,
) -> list[str]:
    """Определяет материалы для «Ремонтных работ» (1-282) по описанию дефекта и его фото.

    У универсальной работы нет состава, поэтому материалы нельзя вывести из работы, как обычно.
    Для каждого такого дефекта — отдельный короткий вызов модели; найденные потребности
    записываются в materials работы и дальше подбираются по прайсам как обычные.
    Ошибка модели по одному дефекту оставляет его без материалов, но не роняет заявку.

    Принимает:
        selection — выбор работ (изменяется на месте: materials у работ 1-282);
        observations — дефекты этапа 1;
        finding_ids — дефекты, которым подставлены «Ремонтные работы»;
        description — описание заявки;
        images — все фото заявки;
        llm — клиент LLM-сервиса;
        max_new_tokens — лимит длины ответа.
    Возвращает: сырые ответы модели (для трассировки).
    """
    findings = {finding.finding_id: finding for finding in observations.findings}
    raw_answers: list[str] = []
    for choice in selection.works:
        if choice.work_id != UNIVERSAL_WORK_ID or choice.finding_id not in finding_ids:
            continue
        finding = findings[choice.finding_id]
        numbers = [n for n in finding.image_numbers if 1 <= n <= len(images)]
        # Расширенный контекст для подбора материалов:
        # - operation: что нужно сделать (замена, ремонт, покраска)
        # - environment: где объект (indoor/outdoor/unknown)
        # - unmatched_explanation: почему не подошли кандидаты из справочника
        defect_context = {
            "object": finding.object_name,
            "issue": finding.visible_issue,
            "operation": finding.operation or "неизвестно",
            "operation_status": finding.operation_status,
            "environment": finding.environment,
        }
        if finding.possible_operations:
            defect_context["possible_operations"] = finding.possible_operations
        payload = {
            "description": description or None,
            "defect": defect_context,
            "unmatched_explanation": choice.reason,  # Почему кандидаты не подошли
        }
        try:
            answer, raw = llm.ask_json(DEFECT_MATERIALS_PROMPT, payload, [images[n - 1] for n in numbers],
                                       DefectMaterials, max_new_tokens=max_new_tokens)
        except (InputTooLong, LLMServiceError) as error:
            logger.warning("Дефект %s: материалы не определены (%s)", finding.finding_id, error)
            continue
        choice.materials = answer.materials
        raw_answers += raw
    return raw_answers
