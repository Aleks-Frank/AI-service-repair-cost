'use strict';

const $ = id => document.getElementById(id);
const selected = [];
const MAX_IMAGES = 4;
const MAX_SOURCE_BYTES = 25 * 1024 * 1024;
const MAX_IMAGE_BYTES = 1.5 * 1024 * 1024;
const MAX_REQUEST_BYTES = 10 * 1024 * 1024;
const initialOutput = $('output').innerHTML;
let preparing = false;
let submitting = false;
const READY = new Set(['result_ready', 'sending', 'delivered', 'delivery_failed']);
const STATUS_LABELS = {
  queued: 'Заявка в очереди…',
  received: 'Заявка принята…',
  processing: 'Анализируем фотографии и подбираем расценки…',
};
const ERRORS = {
  invalid_credentials: 'Неверный API-ключ. Проверьте настройки подключения.',
  authentication_not_configured: 'На backend не настроен API_KEY.',
  invalid_image: 'Не удалось прочитать фотографию. Файл повреждён или передан некорректно.',
  image_too_large: 'Размер фотографии превышает 5 МиБ. Загрузите её заново через форму.',
  image_too_many_pixels: 'Разрешение фотографии превышает 16 мегапикселей. Загрузите её заново через форму.',
  unsupported_image_format: 'Формат фотографии не поддерживается. Нужны JPG, PNG или WEBP.',
  invalid_agent_input: 'Добавьте описание до 4000 символов или до 4 фотографий.',
  llm_failed: 'Ошибка LLM-сервиса. Проверьте его логи.',
  ml_failed: 'Ошибка сервиса эмбеддингов. Проверьте его логи.',
  rag_database_failed: 'Ошибка базы RAG. Проверьте создание таблиц и загрузку справочников.',
  agent_input_too_long: 'Вход модели слишком большой. Уменьшите число фото или описание.',
};

const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));
const fmt = value => value == null || !Number.isFinite(Number(value))
  ? 'Не рассчитано'
  : new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 }).format(Number(value)) + ' ₽';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function showError(message) {
  $('formError').innerHTML = '<div class="error">' + esc(message) + '</div>';
}

function updateControls() {
  const busy = preparing || submitting;
  $('submit').disabled = busy;
  $('newRequest').disabled = busy;
  $('files').disabled = busy;
  $('description').disabled = busy;
  $('drop').setAttribute('aria-disabled', String(busy));
  $('drop').tabIndex = busy ? -1 : 0;
  $('thumbs').querySelectorAll('button').forEach(button => { button.disabled = busy; });
  $('submit').textContent = preparing ? 'Подготавливаем фотографии…'
    : submitting ? 'Рассчитываем…' : 'Рассчитать стоимость →';
}

async function preparePhoto(file) {
  if (file.size > MAX_SOURCE_BYTES) throw new Error('Файл больше 25 МиБ. Уменьшите исходное фото.');
  const header = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const jpeg = header[0] === 255 && header[1] === 216 && header[2] === 255;
  const png = [137, 80, 78, 71, 13, 10, 26, 10].every((byte, i) => header[i] === byte);
  const webp = String.fromCharCode(...header.slice(0, 4)) === 'RIFF'
    && String.fromCharCode(...header.slice(8, 12)) === 'WEBP';
  if (!jpeg && !png && !webp) throw new Error('Нужен файл JPG, PNG или WEBP. Изменение расширения не меняет формат.');
  const type = jpeg ? 'image/jpeg' : png ? 'image/png' : 'image/webp';
  const photo = new File([file], file.name, { type });
  const url = URL.createObjectURL(photo);
  const img = new Image();
  try {
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error('Не удалось прочитать фото. Возможно, файл повреждён.'));
      img.src = url;
    });
    const pixels = img.naturalWidth * img.naturalHeight;
    if (!pixels || pixels > 50_000_000) throw new Error('Фото должно быть не больше 50 мегапикселей. Уменьшите разрешение.');
    if (photo.size <= MAX_IMAGE_BYTES && pixels <= 16_000_000) return photo;
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 2560 / Math.max(img.naturalWidth, img.naturalHeight));
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Браузер не смог подготовить фото. Попробуйте уменьшить файл вручную.');
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(img, 0, 0, canvas.width, canvas.height);
    for (const quality of [0.9, 0.8, 0.7, 0.6]) {
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', quality));
      if (!blob) throw new Error('Не удалось уменьшить фото. Попробуйте другой файл.');
      if (blob.size <= MAX_IMAGE_BYTES) return new File([blob], file.name, { type: 'image/jpeg' });
    }
    throw new Error('Не удалось уменьшить фото до нужного размера. Уменьшите его вручную.');
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function addFiles(files) {
  if (preparing || submitting) return;
  const pending = Array.from(files);
  preparing = true;
  updateControls();
  $('formError').innerHTML = '';
  const errors = [];
  try {
    for (const file of pending) {
      if (selected.length >= MAX_IMAGES) {
        errors.push('Можно загрузить не более 4 фотографий.');
        break;
      }
      try {
        selected.push(await preparePhoto(file));
      } catch (error) {
        errors.push(file.name + ': ' + error.message);
      }
    }
    renderThumbs();
    if (errors.length) showError(errors.join('\n'));
  } finally {
    preparing = false;
    updateControls();
  }
}

function renderThumbs() {
  $('thumbs').innerHTML = '';
  selected.forEach((file, index) => {
    const url = URL.createObjectURL(file);
    const element = document.createElement('div');
    element.className = 'thumb';
    const img = document.createElement('img');
    img.src = url;
    img.onload = img.onerror = () => URL.revokeObjectURL(url);
    img.alt = 'Загруженное фото';
    const button = document.createElement('button');
    button.textContent = '×';
    button.setAttribute('aria-label', 'Удалить фото');
    button.onclick = () => {
      if (preparing || submitting) return;
      selected.splice(index, 1);
      renderThumbs();
    };
    element.append(img, button);
    $('thumbs').append(element);
  });
}

function loading(message, id = '') {
  $('output').className = 'empty';
  $('output').innerHTML = '<div class="loader"></div><strong>' + esc(message)
    + '</strong><p>Обработка может занять несколько минут. Не закрывайте страницу.</p>'
    + (id ? '<p class="muted">ID заявки: ' + esc(id) + '</p>' : '');
}

function resultLine(item, material = false) {
  const quantity = material ? item.buy_qty : item.quantity;
  const unit = material ? item.price_unit : item.unit;
  const price = material ? item.price_rub : item.unit_price_rub;
  const details = quantity == null ? 'Объём не определён' : quantity + ' ' + (unit ?? '');
  return '<div class="line"><span>' + esc(item.name)
    + '<div class="muted">' + esc(details) + ' · ' + esc(fmt(price))
    + (item.note ? '<br>' + esc(item.note) : '') + '</div></span><span>'
    + esc(fmt(item.amount_rub)) + '</span></div>';
}

function showResult(record) {
  const data = record.result;
  if (!data || typeof data !== 'object') throw new Error('Backend не вернул результат заявки.');
  const works = data.works ?? [];
  const materials = data.materials ?? [];
  const notices = [
    ...(data.warnings ?? []),
    ...(data.unknowns ?? []).map(text => 'Уточнить: ' + text),
    ...(data.assumptions ?? []).map(text => 'Допущение: ' + text),
    ...(data.unmatched_works ?? []).map(text => 'Работа без расценки: ' + text),
    ...(data.materials_not_found ?? []).map(item => 'Материал не подобран: ' + item.query),
  ];
  $('output').className = '';
  $('output').innerHTML = '<span class="pill">Предварительная смета</span>'
    + '<p class="muted">ID заявки: ' + esc(record.id) + '</p>'
    + (data.summary ? '<p>' + esc(data.summary) + '</p>' : '')
    + '<div class="muted">Итого по рассчитанным позициям</div>'
    + '<div class="total">' + esc(fmt(data.total_rub)) + '</div>'
    + '<div class="muted">Работы: ' + esc(fmt(data.works_total_rub))
    + ' · Материалы: ' + esc(fmt(data.materials_total_rub)) + '</div>'
    + '<h3>Работы</h3>'
    + (works.length ? works.map(item => resultLine(item)).join('')
      : '<p class="muted">Работы из справочника не подобраны.</p>')
    + (materials.length ? '<h3>Материалы</h3>'
      + materials.map(item => resultLine(item, true)).join('') : '')
    + (data.calculation_complete_for_selected_works === false
      ? '<p class="error">Расчёт работ неполный: проверьте объёмы и неподобранные позиции.</p>' : '')
    + (notices.length ? '<h3>Замечания</h3><ul class="muted">'
      + [...new Set(notices)].map(text => '<li>' + esc(text) + '</li>').join('') + '</ul>' : '')
    + '<p class="muted">Фактическую стоимость и состав работ должен проверить специалист.</p>';
}

function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.onerror = () => reject(new Error('Не удалось прочитать фотографию.'));
    reader.readAsDataURL(file);
  });
}

async function api(path, key, options = {}) {
  const response = await fetch('/api/v1/requests' + path, {
    ...options,
    headers: { 'Content-Type': 'application/json', 'X-API-Key': key },
    cache: 'no-store',
    signal: AbortSignal.timeout(60000),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 413) throw new Error('Размер запроса превышает 10 МиБ. Уменьшите фото.');
    const detail = data?.detail;
    throw new Error(ERRORS[detail?.code] ?? detail?.message ?? ('Ошибка API: HTTP ' + response.status));
  }
  if (!data) throw new Error('API вернул ответ без JSON. Проверьте настройки Nginx.');
  return data;
}

async function waitForResult(id, key) {
  const deadline = Date.now() + 60 * 60 * 1000;
  while (Date.now() < deadline) {
    const record = await api('/' + encodeURIComponent(id), key);
    if (record.status === 'processing_failed') {
      throw new Error(ERRORS[record.last_error] ?? ('Ошибка обработки: ' + (record.last_error ?? 'неизвестна')));
    }
    // delivery_failed относится к Битрикс24: сама смета уже готова.
    if (READY.has(record.status)) return record;
    loading(STATUS_LABELS[record.status] ?? 'Ожидаем результат…', id);
    await sleep(2500);
  }
  throw new Error('Время ожидания истекло. Заявка может продолжать обрабатываться.');
}

$('newRequest').onclick = () => {
  if (preparing || submitting) return;
  selected.length = 0;
  $('files').value = '';
  $('description').value = '';
  $('formError').innerHTML = '';
  $('drop').classList.remove('over');
  renderThumbs();
  $('output').className = 'empty';
  $('output').innerHTML = initialOutput;
  $('description').focus();
};

$('drop').onclick = () => { if (!preparing && !submitting) $('files').click(); };
$('drop').onkeydown = event => {
  if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); $('drop').click(); }
};
$('files').onchange = event => { addFiles(event.target.files); event.target.value = ''; };
$('drop').ondragover = event => { event.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = event => {
  event.preventDefault(); $('drop').classList.remove('over'); addFiles(event.dataTransfer.files);
};

$('submit').onclick = async () => {
  if (preparing || submitting) return;
  const description = $('description').value.trim();
  const key = $('apiKey').value.trim();
  if (!selected.length && !description) { showError('Добавьте хотя бы фотографию или описание.'); return; }
  if (description.length > 4000) { showError('Описание должно быть не длиннее 4000 символов.'); return; }
  if (!key) {
    $('connection').open = true;
    $('apiKey').focus();
    showError('Укажите API-ключ из backend/.env в настройках подключения.');
    return;
  }
  $('formError').innerHTML = '';
  submitting = true;
  updateControls();
  loading('Отправляем заявку…');
  let id = '';
  try {
    const images = await Promise.all(selected.map(fileBase64));
    const body = JSON.stringify({ data: { description, images } });
    if (new Blob([body]).size > MAX_REQUEST_BYTES) {
      throw new Error('Фото в base64 и описание занимают больше 10 МиБ. Уменьшите размер или число фото.');
    }
    const receipt = await api('', key, { method: 'POST', body });
    id = receipt.request_id;
    if (!id) throw new Error('API не вернул request_id.');
    loading('Заявка принята…', id);
    showResult(await waitForResult(id, key));
  } catch (error) {
    $('output').className = 'empty';
    $('output').innerHTML = '<div class="symbol">!</div><strong>Не удалось получить смету</strong>'
      + '<p>' + esc(error.message) + '</p>'
      + (id ? '<p class="muted">ID заявки: ' + esc(id) + '</p>' : '');
    showError(error.message + (id ? '\nID заявки: ' + id : ''));
  } finally {
    submitting = false;
    updateControls();
  }
};
