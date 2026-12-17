"""Стык LLM и RAG: поиск расценок-кандидатов для каждого дефекта, найденного на фото.

LLM на первом этапе для каждого дефекта формулирует 1–3 поисковых запроса
(«смена розетки», «ремонт штукатурки стен»). Здесь по каждому запросу вызывается
гибридный поиск RAG-модуля, результаты объединяются, и для дефекта остаются лучшие
кандидаты. Именно этот список модель увидит на втором этапе — выбрать можно только из него.
"""

import re
import time

from sqlalchemy import select

from rag.db import Rate
from rag.history import EXCLUDED_CODES, Suggestion
from rag.repair_context import unrelated_history
from rag.normalizers import normalize_for_match
from rag.prices_db import Material
from rag.retriever import HybridRetriever, MaterialRetriever
from rag.term_dictionary import stems
from llm.estimator.compatibility import action_of, excluded_lamp_change, item_scale_conflict, work_conflicts, work_object
from llm.estimator.schemas import Finding, Observations, Selection, WorkChoice
from llm.estimator.llm_client import LLMServiceClient
from llm.estimator.product_needs import lamp_search_query, product_conflict
from llm.estimator.scope_review import towel_venting

# Универсальная расценка «Ремонтные работы» (чел.-ч): по указанию заказчика ставится, если для дефекта
# в ПЗР нет подходящей работы.
UNIVERSAL_WORK_ID = "1-282"
# Сколько расценок брать с каждого запроса в общий пул дефекта (до общего переранжирования).
POOL_PER_QUERY = 15
# Сколько ближайших позиций ПЗР назвать сметчику в примечании к «Ремонтным работам».
UNIVERSAL_HINTS = 3


def _candidate(rate: Rate, score: float) -> dict:
    """Превращает расценку из БД в словарь кандидата для промпта и расчёта.

    Принимает: rate — строка таблицы rates; score — оценка релевантности из поиска.
    Возвращает: словарь с кодом, наименованием, составом, единицей, ценой и источником.
    """
    return {
        "work_id": rate.code,
        "name": rate.name,
        "composition": rate.work_composition or "",
        "unit": rate.unit,
        # Цена строкой, чтобы Decimal не терял точность при сериализации в JSON.
        # Если unit_price = None, возвращаем "0" вместо "None" (иначе Decimal() падает).
        "unit_price_rub": str(rate.unit_price) if rate.unit_price is not None else "0",
        "section": rate.section_title,
        "norm_reference": rate.norm_reference,
        "source_sheet": rate.source_sheet,
        "source_row": rate.source_row,
        # Замечания к данным справочника (найдены при загрузке) — попадут в предупреждения сметы.
        "data_issues": [issue["message"] for issue in rate.issues],
        "retrieval_score": round(score, 4),
        "finding_ids": [],
    }


# Шаблонные фразы обращений (ГИС ЖКХ, письма), которые не описывают дефект: при поиске по тексту
# заявки они вырезаются, иначе запрос «Номер обращения … Дата получения …» тянет случайные работы.
_TEMPLATE_PATTERNS = [
    r"номер обращения[:\s]*[\d-]+",
    r"дата получения обращения[:\s]*[\d.:\s]+",
    r"адрес дома/территории",
    # Фрагменты адреса: область, город, улица, дом, квартира, подъезд, этаж.
    r"\b[а-яё-]+ская обл\.?",
    r"\bг\.\s*[а-яё-]+",
    r"\b(ул|пр|пер|б-р|ш)\.\s*[а-яё0-9 -]+?(?=,|\.|$)",
    r"\b(д|кв|корп|стр)\.\s*[\d/а-яё]+",
    r"прошу (вас )?рассмотреть (мо[её] )?обращение[^.]*",
    r"предоставить ответ в установленный срок",
    r"прилагаю фотографи[ия][^.]*",
    r"\b\d{2}-\d{4}-\d+\b",
]
# Сколько символов текста заявки идёт в запрос (длинный текст размывает вектор запроса).
DESCRIPTION_QUERY_LIMIT = 300
# Меньше стольких содержательных слов (от 4 букв) — текст не годится для отдельного поиска.
DESCRIPTION_MIN_WORDS = 3
# Слова просьбы и вежливости: дефект не описывают и в счёт содержательных не идут.
_FILLER_WORDS = {"прошу", "просим", "просьба", "принять", "меры", "срочно", "помочь", "пожалуйста",
                 "добрый", "день", "здравствуйте", "спасибо", "заранее", "года", "сентября", "октября"}


def description_query(description: str | None) -> str | None:
    """Готовит текст заявки к поиску: убирает шаблонные фразы обращений и номера.

    Принимает: description — исходный текст заявки.
    Возвращает: строку запроса или None, если содержательных слов слишком мало.
    """
    text = (description or "").lower()
    for pattern in _TEMPLATE_PATTERNS:
        text = re.sub(pattern, " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,;:-")
    words = [word for word in re.findall(r"[а-яё]{4,}", text) if word not in _FILLER_WORDS]
    if len(words) < DESCRIPTION_MIN_WORDS:
        return None
    return text[:DESCRIPTION_QUERY_LIMIT]


def history_shortlist(ranked: list[str], names: dict[str, str], hints: list[str], finding: Finding,
                      limit: int, slots: int, *, source: str = "") -> list[str]:
    """Сохраняет лучшие подсказки в пределах лимита, оставляет порядок общего ранжирования."""
    if not 0 <= slots <= limit:
        raise ValueError("Число мест истории вне лимита кандидатов")
    keep = {code for code in hints[:slots] if code not in EXCLUDED_CODES and code in ranked
            and not unrelated_history(source, names[code])
            and not work_conflicts(finding.operation, finding.environment, names[code])}
    for code in ranked:
        if len(keep) >= limit:
            break
        keep.add(code)
    return [code for code in ranked if code in keep]


def refine_options(codes, top, names, finding, source, protected=()):
    """Заполнить места заведомо несовместимых вариантов. Сохраняем лимит и порядок BGE."""
    if not top:
        return []
    text = source.lower()
    if "уплотнител" in text and "двер" in text and not re.search(r"окон|холодильник|не замен|без замен", text):
        # Утепление самоклеящейся лентой и смена уплотнительной резины различаются.
        # Предлагаем сравнить технологии, не угадываем толщину резины.
        seal = next((c for c in codes if c not in EXCLUDED_CODES and
                     re.match(r"^смена уплотнительной резины .*двер", names[c], re.I)), None)
        victim = next((c for c in reversed(top[3:]) if c not in protected and
                       not re.search(r"уплотнит|резин", names[c], re.I)), None)
        if seal and seal not in top and victim:
            return [c for c in codes if c in (set(top) - {victim}) | {seal}]
    if not re.search(r"\bламп", text) or re.search(
        r"висит на провод|закреп|креплен|оторва|отвали|болтает|патрон|не в ламп|"
        r"ламп\w* (?:менять|заменять) не|без замены ламп|не заменять ламп", text
    ):
        return top
    tokens = stems(text)

    def compatible(code):
        title = names[code]
        if code in EXCLUDED_CODES or excluded_lamp_change(source, title):
            return False
        operation = finding.operation if finding.operation_status == "confirmed" else ""
        return not work_conflicts(operation, finding.environment, title)

    # Гипотеза модели о месте и операции не должна сама по себе выкинуть расценку.
    # Заменять можно лишь при прямом совпадении предмета с первичным текстом.
    kept = set(top)
    for code in codes:
        if code in kept or not re.match(r"^(?:смена|замена) ламп\b", names[code], re.IGNORECASE):
            continue
        if not compatible(code):
            continue
        displaced = next((c for c in reversed(top) if c in kept and c not in protected
                          and not compatible(c) and not (tokens & stems(work_object(names[c])))), None)
        if not displaced:
            break
        kept.remove(displaced)
        kept.add(code)
    # Смена трубок, замена корпуса и переоборудование требуют разного состава материалов.
    # В неоднозначной заявке показываем вариант из пула, не назначая его автоматически.
    if (finding.environment == "indoor" and len(top) >= 5
            and not re.search(
                r"наружн|уличн|накаливан|без (?:передел|модерн)|не (?:передел|модерн)|только|"
                r"\b(?:[еe]\s*(?:14|27|40)|g[uхx]?\s*(?:5|9|10|53))\b", text)
            and not re.search(r"не (?:замен|меня)|без переоборуд|не переоборуд|проводк|замен\w* светильник", text)
            and any(re.search(r"\b(?:т8|t8|g13|люминесцент)", names[c], re.IGNORECASE) for c in kept)):
        # ПЗР описывает переделку корпуса, но нормирует её на лампу.
        # Для сравнения допускаем этот вариант даже при гипотезе «замена лампы».
        # Совместимость с исходным поручением проверяется отдельно перед начислением.
        option = next((c for c in codes if c not in EXCLUDED_CODES and re.search(
            r"^модернизация .*светильник.*светодиодн.*ламп", names[c], re.IGNORECASE)), None)
        if option and option not in kept:
            removable = [c for c in reversed(codes) if c in kept and c not in protected and c not in top[:3]
                         and not re.match(r"^(?:смена|замена) ламп\b", names[c], re.IGNORECASE)]
            # Две одинаковые наружные расценки не нужны в заявке из помещения.
            if ({"2-221", "2-245"} <= kept and names["2-221"] == names["2-245"]
                    and "наружн" in names["2-221"].lower()):
                removable = [c for c in reversed(top) if c in {"2-221", "2-245"} and c not in protected] + removable
            if removable:
                kept.remove(removable[0])
                kept.add(option)
    return [c for c in codes if c in kept]


def find_candidates(
    retriever: HybridRetriever,
    observations: Observations,
    per_finding: int = 6,
    log: dict | None = None,
    description: str | None = None,
    extra_queries: list[str] | None = None,
    use_pool_reranking: bool = True,
    llm: LLMServiceClient | None = None,
    use_hyde: bool = True,
    use_synonyms: bool = True,
    history_hits: list[Suggestion] | None = None,
    history_slots: int = 0,
) -> list[dict]:
    """Подбирает расценки-кандидаты для каждого дефекта через RAG-модуль.

    Для каждого дефекта ищем по нескольким веткам запросов и собираем общий пул расценок;
    reranker один раз оценивает пул относительно общего запроса (текст заявки + объект и проблема),
    остаются per_finding лучших. Ветки:
        finding_query — поисковые запросы модели из этапа 1 (search_queries);
        hyde — HyDE-расширенные запросы (гипотетический ответ из ПЗР);
        synonyms — запросы с синонимами операций;
        object_issue — связка «объект + проблема» из этапа 1;
        description — исходный текст заявки без шаблонных фраз (если передан description);
        dictionary — дополнительные запросы (если переданы extra_queries, например расширения словаря).
    Каждый запрос возвращает per_finding результатов, так что глубина выдачи меняется одним параметром.
    Одна расценка может подходить нескольким дефектам — тогда у неё несколько finding_ids.
    Универсальная «Ремонтные работы» (1-282) в кандидаты не попадает ни из одной ветки: её назначает
    код, если модель не нашла конкретной работы (add_universal_works).

    Принимает:
        retriever — гибридный поиск RAG-модуля;
        observations — результат анализа фото (дефекты и запросы);
        per_finding — сколько кандидатов оставить на дефект (и сколько брать с каждого запроса);
        log — словарь для трассировки (дополняется на месте): по finding_id — запросы с ветками,
            все найденные расценки до отбора (с ветками, местом и оценкой) и исключённые универсальные;
        description — исходный текст заявки для ветки description; None — ветка не используется;
        extra_queries — запросы ветки dictionary; None — ветка не используется;
        use_pool_reranking — переранжировать ли полный пул через reranker (True) или нет (False);
        llm — клиент LLM для генерации HyDE-запросов; None — ветка HyDE не используется;
        use_hyde — использовать ли HyDE-расширение (требует llm);
        use_synonyms — использовать ли расширение синонимами.
        history_hits — подсказки для всей заявки. Сравнение с остальными работами только через reranker.
        history_slots — сохранить до N первых подсказок в выдаче при единственном дефекте.
    Возвращает: список кандидатов-словарей (без повторов, с finding_ids).
    """
    shared = []
    raw_text = description_query(description)
    if raw_text is not None:
        shared.append(("description", raw_text))
    shared += [("dictionary", query) for query in extra_queries or []]
    # Общий пул (EXP-C1): оценки reranker разных запросов между собой не сравнимы — расценка,
    # найденная по тексту жильца, проигрывала найденным по запросам модели и не доходила до модели.
    # Поэтому пул собирается по RRF без reranker, а reranker один раз оценивает весь пул относительно
    # общего запроса «текст заявки + объект и проблема». На 10 АВР: 3 → 6 из 11 работ мастера в кандидатах.
    # Поиск без rerank_texts (заглушки в тестах) работает по-старому: max оценки по запросам.
    pooled = hasattr(retriever, "rerank_texts")
    historical = [hit for hit in history_hits or [] if hit.code not in EXCLUDED_CODES]
    if historical and not (pooled and use_pool_reranking):
        raise ValueError("Для добавления работ из истории нужен общий reranker")
    rates_by_code = retriever.priced_rates([h.code for h in historical]) if historical else {}
    merged: dict[str, dict] = {}
    # На срок одной заявки. Источники и ранги дублей остаются в trace.
    searches, expansions = {}, {}
    for finding in observations.findings:
        best: dict[str, tuple[float, Rate]] = {}
        found_by: dict[str, list[dict]] = {}

        hyde_errors = []
        elapsed, reused = {}, 0
        start = time.monotonic()
        # Базовые запросы
        queries = [*(("finding_query", q) for q in finding.search_queries),
                   ("object_issue", f"{finding.object_name} {finding.visible_issue}"), *shared]

        # HyDE: генерируем гипотетические ответы из ПЗР
        if use_hyde and llm is not None:
            from llm.estimator.query_expansion import generate_hyde_query
            for original_query in finding.search_queries:
                try:
                    if original_query not in expansions:
                        expansions[original_query] = generate_hyde_query(llm, original_query)
                    hyde_query = expansions[original_query]
                    if hyde_query and hyde_query.lower() != original_query.lower():
                        queries.append(("hyde", hyde_query))
                except Exception as error:
                    hyde_errors.append(type(error).__name__)

        elapsed["hyde_generation"] = time.monotonic() - start
        # Синонимы: расширяем операции
        if use_synonyms:
            from llm.estimator.query_expansion import expand_with_synonyms
            for original_query in finding.search_queries:
                expanded = expand_with_synonyms(original_query)
                # Пропускаем исходный запрос (он уже в finding_query)
                for synonym_query in expanded[1:]:
                    queries.append(("synonyms", synonym_query))

        for query_number, (branch, query) in enumerate(queries, 1):
            start = time.monotonic()
            if query in searches:
                reused += 1
            elif pooled:
                searches[query] = list(retriever.search(query, top_k=max(per_finding, POOL_PER_QUERY), use_reranker=False).hits)
            else:
                searches[query] = list(retriever.search(query, top_k=per_finding).hits)
            hits = searches[query]
            elapsed[branch] = elapsed.get(branch, 0) + time.monotonic() - start
            for rank, hit in enumerate(hits, start=1):
                # Основная оценка — reranker; если он не применялся, берём балл RRF.
                score = hit.rerank_score if hit.rerank_score is not None else hit.rrf_score
                code = hit.item.code
                found_by.setdefault(code, []).append({
                    "branch": branch, "query_number": query_number, "rank": rank, "score": round(score, 4),
                    "rrf_score": hit.rrf_score, "rrf_rank": rank if pooled else None,
                    "dense_rank": getattr(hit, "dense_rank", None),
                    "lexical_rank": getattr(hit, "lexical_rank", None),
                    "query_rerank_score": hit.rerank_score,
                })
                if code not in best or score > best[code][0]:
                    best[code] = (score, hit.item)
        # Веса истории и RRF имеют разные шкалы. В общий пул добавляется только позиция ПЗР.
        for rank, suggestion in enumerate(historical, 1):
            code = suggestion.code
            if code not in rates_by_code:
                continue
            best.setdefault(code, (0.0, rates_by_code[code]))
            found_by.setdefault(code, []).append({
                "branch": "history", "rank": rank, "support": suggestion.support, "weight": suggestion.weight,
            })
        if pooled and use_pool_reranking and best:
            common = f"{finding.object_name}: {finding.visible_issue}"
            if raw_text:
                common = f"{raw_text}. {common}"
            rates = [rate for _, rate in best.values()]
            start = time.monotonic()
            scores = retriever.rerank_texts(common, [rate.search_text for rate in rates])
            elapsed["pool_reranking"] = time.monotonic() - start
            best = {rate.code: (float(score), rate) for score, rate in zip(scores, rates, strict=True)}
        ranked = sorted(best.values(), key=lambda pair: pair[0], reverse=True)
        if log is not None:
            log[finding.finding_id] = {
                "hyde_errors": hyde_errors, "reused_queries": reused,
                "branch_seconds": {k: round(v, 4) for k, v in elapsed.items()},
                "queries": [query for _, query in queries],
                "query_branches": [{"branch": branch, "query": query} for branch, query in queries],
                "retrieved": [{"work_id": rate.code, "name": rate.name, "score": round(score, 4),
                               "pool_rerank_score": score if pooled and use_pool_reranking else None,
                               "found_by": found_by[rate.code]} for score, rate in ranked],
                "excluded": [rate.code for _, rate in ranked if rate.code == UNIVERSAL_WORK_ID],
            }
        # Исключение — по коду, до отбора лучших: место 1-282 занимает следующая конкретная работа.
        codes = [rate.code for _, rate in ranked if rate.code != UNIVERSAL_WORK_ID]
        top = codes[:per_finding]
        hints = []
        names = {rate.code: rate.name for _, rate in ranked}
        if history_slots and historical and len(observations.findings) == 1:
            hints = [h.code for h in historical if h.code in rates_by_code]
            top = history_shortlist(codes, names, hints, finding, per_finding, history_slots,
                                    source=description or "")
            if log is not None:
                log[finding.finding_id]["history_unrelated"] = [
                    code for code in hints if unrelated_history(description or "", names[code])]
                log[finding.finding_id]["history_added"] = [c for c in top if c not in codes[:per_finding]]
                log[finding.finding_id]["history_displaced"] = [c for c in codes[:per_finding] if c not in top]
        if pooled and use_pool_reranking:
            source = description if description and len(observations.findings) == 1 else finding.object_name
            revised = refine_options(codes, top, names, finding, source, hints[:history_slots])
            if revised != top and log is not None:
                log[finding.finding_id]["option_review"] = {"before": top, "after": revised}
            top = revised
        for code in top:
            score, rate = best[code]
            item = merged.setdefault(rate.code, _candidate(rate, score))
            item["finding_ids"].append(finding.finding_id)
            if len(observations.findings) > 1:
                item.setdefault("finding_scores", {})[finding.finding_id] = score
    return list(merged.values())


def finding_score(candidate: dict, finding_id: str) -> float:
    """Оценка относится к паре дефекта и расценки. Старые кандидаты хранят одно значение."""
    scores = candidate.get("finding_scores")
    return scores.get(finding_id, 0.0) if scores else candidate.get("retrieval_score", 0.0)


def _object_stems(text: str) -> set[str]:
    # Беглая гласная и уточнения состояния в «смазать неисправный дверной замок».
    return {"замк" if word == "замок" else word for word in stems(text)
            if word not in {"неисправн", "поврежденн", "сломанн", "дефектн"}}


def _specific_object(action: str | None, text: str) -> str | None:
    """Объект составной операции, который может стоять после предлога или в скобках."""
    text = text.casefold().replace("ё", "е")
    if action == "sealing" and re.search(r"\b(?:счетчик|водомер|ипу\b|прибор\w*\s+учета)", text):
        return "meter"
    if action == "reprogramming" and re.search(r"\bосвещен", text):
        if re.search(r"\b(?:уличн|наружн|дворов|придомов)", text):
            return "outdoor_lighting"
    if action == "venting" and re.search(r"\b(?:отоплен|теплоснабж|батаре|радиатор)", text):
        return "heating"
    if action == "inspection" and re.search(r"\b(?:регулятор\w*\s+(?:перепада\s+)?давлен|редуктор)", text):
        if not re.search(r"\b(?:газов|механическ|привод|двигател)", text):
            return "pressure_regulator"
    return None


def catalog_matches(finding: Finding, catalog: list[Rate], description: str = "") -> list[dict]:
    """Вторая проверка по названиям всего ПЗР. Совпадение даёт кандидата, но не назначает цену."""
    operation = finding.operation.strip()
    if finding.operation_status != "confirmed" and action_of(description) and work_object(description):
        operation = description
    elif not action_of(operation):
        operation = next((s for s in [description, *finding.search_queries] if action_of(s)), operation)
    action = action_of(operation)
    obj = _object_stems(work_object(operation)) or _object_stems(finding.object_name)
    phrases = {normalize_for_match(s).strip(" .") for s in
               [operation, finding.object_name, description, *finding.search_queries] if s}
    source = f"{operation} {finding.object_name} {description}"
    context = stems(source)
    specific = _specific_object(action, source)
    if action == "venting" and towel_venting(description or finding.visible_issue):
        specific = "heating"
    matches = []
    for rate in catalog:
        if rate.code == UNIVERSAL_WORK_ID:
            continue
        literal = normalize_for_match(rate.name).strip(" .") in phrases
        # В ПЗР встречаются двойные действия («Замена, установка дверной ручки»).
        # Слова «при ремонтных работах» в конце названия не задают операцию.
        title = re.split(r"\b(?:при|после) ремонтных работ", rate.name, flags=re.I)[0]
        variants = [title]
        pair = re.match(r"^(\w+)\s*[,/]\s*(\w+)\s+(.+)$", title)
        if pair and action_of(pair[1]) and action_of(pair[2]):
            variants = [f"{verb} {pair[3]}" for verb in (pair[1], pair[2])]
        if action and not any(action_of(v) == action for v in variants):
            continue
        other = _object_stems(work_object(variants[0]))
        # Одного общего прилагательного («дверной», «водяной») недостаточно.
        if action in {"sealing", "reprogramming", "venting"} or specific:
            same_object = specific is not None and specific == _specific_object(action, title)
        else:
            same_object = bool(obj and other) and (obj <= other or other <= obj)
        if not literal and not (action and same_object):
            continue
        if work_conflicts(operation, finding.environment, rate.name) or excluded_lamp_change(description, rate.name):
            continue
        item = _candidate(rate, 0.0)
        item["finding_ids"] = [finding.finding_id]
        matches.append((literal, len(context & stems(rate.name)), item))
    return [item for _, _, item in sorted(matches, key=lambda match: match[:2], reverse=True)]


# Состояния дефекта после выбора работ (statuses в add_universal_works и трассировке).
#   matched — выбрана конкретная работа из кандидатов;
#   no_candidates — поиск не нашёл ни одной конкретной расценки;
#   model_unmatched — модель ответила и объяснила, что ни один кандидат не подходит;
#   model_empty — модель дважды не дала решения (ни работ, ни объяснения);
#   invalid_selection — модель дважды назвала work_id не из кандидатов или чужой finding_id;
#   llm_error — модель дважды вернула ответ не по схеме (невалидный JSON);
#   compatibility_rejected — все выбранные моделью позиции отклонены проверкой совместимости
#       (compatibility.py: другая операция, деталь вместо узла, другая среда);
#   needs_review — в ПЗР есть подходящие по названию варианты, нужна проверка сметчика.
# Ошибки модели — не повод для 1-282: дефект остаётся без работы с предупреждением.
FALLBACK_STATUSES = {"no_candidates", "model_unmatched", "compatibility_rejected"}
_FALLBACK_NOTES = {
    "no_candidates": "Поиск не нашёл расценок для дефекта",
    "model_unmatched": "Модель не нашла подходящей работы среди кандидатов",
    "compatibility_rejected": "Выбранные моделью позиции не совпали с операцией дефекта и отклонены",
}


def add_universal_works(
    selection: Selection,
    observations: Observations,
    candidates: list[dict],
    retriever: HybridRetriever,
    statuses: dict[str, dict],
) -> dict[tuple[str, str], str]:
    """Добавляет 1-282 только после безрезультатного поиска и проверки названий ПЗР.

    Дефект покрыт, если у него есть работа (в works или alternatives) с work_id из кандидатов
    именно этого дефекта — проверка по коду и finding_id. Покрытый дефект получает статус matched.
    Непокрытый — 1-282 только после дополнительной проверки справочника без совпадений.
    При ошибке модели (model_empty, invalid_selection, llm_error) работа не ставится.

    Объём не задаётся — при расчёте подставится минимум 1 чел.-ч. В примечании называются ближайшие
    найденные позиции ПЗР (по убыванию оценки поиска): различить «работы нет в справочнике» и
    «модель не выбрала подходящую» по оценке поиска нельзя — reranker оценивает похожесть текста,
    а не пригодность работы (неподходящие позиции получали и 0,99), поэтому решает сметчик.

    Принимает:
        selection — выбор модели (изменяется на месте: works дополняется);
        observations — дефекты этапа 1;
        candidates — кандидаты RAG (изменяется на месте: дефекты добавляются в finding_ids 1-282);
        retriever — поиск по ПЗР (нужна сессия базы);
        statuses — {finding_id: {"status": …}} из select_for_finding (изменяется на месте:
            итоговый status, у 1-282 — fallback_reason).
    Возвращает: {(finding_id, work_id): примечание} для добавленных работ.
    """
    allowed = {item["work_id"]: item for item in candidates}
    covered = {
        choice.finding_id for choice in [*selection.works, *selection.alternatives]
        if choice.work_id != UNIVERSAL_WORK_ID
        and choice.work_id in allowed and choice.finding_id in allowed[choice.work_id]["finding_ids"]
    }
    notes: dict[tuple[str, str], str] = {}
    universal = allowed.get(UNIVERSAL_WORK_ID)
    for finding in observations.findings:
        state = statuses.setdefault(finding.finding_id, {"status": "model_empty"})
        if finding.finding_id in covered:
            state["status"] = "matched"
            continue
        if state["status"] not in FALLBACK_STATUSES or state.get("catalog_matches") != []:
            continue
        if universal is None:
            rate = retriever.session.scalar(select(Rate).where(Rate.code == UNIVERSAL_WORK_ID))
            if rate is None:
                continue
            universal = _candidate(rate, 0.0)
            candidates.append(universal)
        universal["finding_ids"].append(finding.finding_id)
        state["fallback_reason"] = state["status"]
        selection.works.append(WorkChoice(
            finding_id=finding.finding_id,
            work_id=UNIVERSAL_WORK_ID,
            reason=f"{finding.object_name}: {finding.visible_issue}"[:800],
        ))
        own = sorted((item for item in candidates
                      if finding.finding_id in item["finding_ids"] and item["work_id"] != UNIVERSAL_WORK_ID),
                     key=lambda item: finding_score(item, finding.finding_id), reverse=True)[:UNIVERSAL_HINTS]
        hints = "; ".join(f"{item['work_id']} {item['name'][:60]}" for item in own)
        notes[(finding.finding_id, UNIVERSAL_WORK_ID)] = (
            f"{_FALLBACK_NOTES[state['status']]} — подставлены «Ремонтные работы», 1 чел.-ч; уточните состав и объём. "
            "Поиск и проверка названий не выявили подходящей работы. Отсутствие расценки "
            "в ПЗР не подтверждено — проверьте справочник."
            + (f" Ближайшие позиции ПЗР: {hints}." if hints else "")
        )
    return notes


def find_material_candidates(retriever: MaterialRetriever, needs: list[dict], per_need: int = 5,
                             log: dict | None = None) -> dict[str, list[dict]]:
    """Подбирает кандидатов типа товара для каждой потребности в материалах.

    Один и тот же товар у разных поставщиков (одинаковый артикул производителя) показывается
    модели один раз: на этом шаге выбирается «какой товар», а «у кого дешевле» решает код позже.

    Принимает:
        retriever — поиск по прайсам;
        needs — потребности из materials.collect_needs;
        per_need — сколько разных товаров оставить на потребность;
        log — если задан, сюда пишутся отброшенные товары {need_id: [{name, reason}]}.
    Товар другого масштаба (светильник на запрос «лампа» и наоборот, compatibility.item_scale_conflict)
    модели не показывается (эксперимент B7).
    Возвращает: {need_id: [кандидат-словарь]} — артикул, наименование, категория, базовая единица,
        оценка поиска и id позиции в базе (для подбора поставщика).
    """
    result: dict[str, list[dict]] = {}
    searches = {}
    for need in needs:
        unique: dict[str, dict] = {}
        # Берём с запасом: часть результатов — тот же товар у других поставщиков.
        query = lamp_search_query(need)
        if query not in searches:
            searches[query] = list(retriever.search(query, top_k=per_need * 3).hits)
        for hit in searches[query]:
            material: Material = hit.item  # type: ignore[assignment]
            if material.article in unique or len(unique) >= per_need:
                continue
            reason = (product_conflict(need, material.name, material.base_unit) if need.get("product")
                      else item_scale_conflict(need["query"], material.name))
            if reason:
                if log is not None:
                    log.setdefault(need["need_id"], []).append({"name": material.name, "reason": reason})
                continue
            unique[material.article] = {
                "material_id": material.id,
                "article": material.article,
                "name": material.name,
                "category": material.category,
                "unit": material.base_unit,
                "supplier": material.supplier_code,
                "retrieval_score": round(hit.rerank_score if hit.rerank_score is not None else hit.rrf_score, 4),
            }
        result[need["need_id"]] = list(unique.values())
    return result
