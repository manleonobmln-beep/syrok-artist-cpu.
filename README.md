# Syrok Artist CPU

Генератор изображений на CPU без платных API и ключей.

## Модель
`IDKiro/sdxs-512-dreamshaper` (открытые веса, CreativeML OpenRAIL++): Stable Diffusion 1.x,
дистиллированная до **одного шага**. Веса загружаются в bfloat16, ~1.1 ГБ RAM после загрузки.
Генерация 512x512 занимает 1-3 с на 2 vCPU.

## Требования к ресурсам
- RAM: не меньше ~1.3 ГБ свободно для процесса (рекомендуется лимит сервиса 2 ГБ).
  Если лимит cgroup ниже `ARTIST_MIN_MEMORY_MB` (1300), сервис не грузит модель, а отвечает
  понятной ошибкой (`/artist/status` -> `model_state: insufficient_memory`, задача -> `failed`).
- Диск: ~1.8 ГБ под веса (скачиваются при сборке образа).
- Безопасный фильтр (safety checker) отключён: он добавил бы ~1.2 ГБ RAM.

## API
- `GET /artist/status` - состояние модели, лимит памяти.
- `POST /artist/generate-async` - `{prompt, width, height, seed, steps, format?}` -> `{job_id, status_url}`.
  `width/height` кратны 8, 256..512. `format`: `png` (по умолчанию), `jpeg`, `webp`.
  `steps` принимается для совместимости, но модель одношаговая: используется 1
  (в ответе `steps_requested` / `steps_used`).
- `GET /artist/jobs/{job_id}` - `status`: queued/running/completed/failed. При `completed`:
  `image_data_url` (и `imageDataUrl`), `image_url`, `mime_type`, `width`, `height`, `seed`,
  `validation`, `prompt_info`.
- `GET /artist/images/{job_id}` - сам файл изображения.
- `POST /artist/generate` - синхронный вариант.
- `GET /artist/test-images` - генерирует 2 разные тестовые картинки подряд, возвращает ссылки и проверки;
  `GET /artist/test-images/preview` - то же в виде HTML-страницы с превью.

## Проверка результата
Каждое изображение перед выдачей декодируется (Pillow), проверяются формат, размер,
стандартное отклонение, динамический диапазон, число цветов и корреляция соседних пикселей
(отсекает однотонные картинки и белый шум). Не прошло - задача `failed`, не `completed`.

## Prompt и лимит CLIP 77 токенов
Если промпт длиннее 75 токенов, он сжимается осознанно: убираются дубли и служебные
инструкции ("keyframe 8 of 8", "keep the same ... throughout the sequence"), затем фильтрующие
слова, затем целые фразы с конца. Что убрано - в `prompt_info.dropped`.

## Запуск
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8000

Тесты: `pip install pytest && pytest tests`.

Переменные: `ARTIST_MODEL_TOKEN` (необязательный Bearer-токен), `ARTIST_CPU_THREADS` (2),
`ARTIST_MAX_SIDE` (512), `ARTIST_MIN_MEMORY_MB` (1300), `ARTIST_PRELOAD` (1), `MODEL_ID`, `MODEL_REVISION`.
