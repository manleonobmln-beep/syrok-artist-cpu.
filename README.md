---
title: Syrok Artist
emoji: 🧀
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 5.29.0
python_version: 3.10
app_file: app.py
pinned: false
---

Syrok Artist — тестовый генератор изображений на Hugging Face ZeroGPU.

# Syrok Artist — Hugging Face ZeroGPU edition

Это отдельная Gradio-версия для Hugging Face Spaces ZeroGPU. Она не использует Agnes и не вызывает платный API-генератор.

## Важно до создания Space

- В настройках Space нужно выбрать ZeroGPU (`zero-a10g`).
- Бесплатный личный аккаунт может размещать до 2 ZeroGPU Spaces, только если аккаунту больше 30 дней и подтверждена почта.
- Бесплатная квота генерации ограничена примерно 5 минутами GPU в сутки на аккаунт; возможна очередь.
- ZeroGPU работает только с Gradio SDK. Docker-версия из предыдущего архива для этого тарифа не подходит.
- Не включай платный тариф, не добавляй карту и не покупай кредиты.

## Создание

1. Создай новый Space с SDK `Gradio`.
2. Выбери ZeroGPU hardware, если интерфейс предлагает выбор.
3. Загрузи `app.py` и `requirements.txt`.
4. В Settings → Variables and secrets добавь Secret `ARTIST_API_TOKEN` со случайным длинным значением.
5. Не публикуй токен в чате, Git или README.
6. Добавь переменную `MODEL_ID` только если хочешь использовать другую совместимую модель.
7. Дождись сборки. Открой Space и проверь, что модель загрузилась без ошибок.

## Railway

Эта версия отдаёт результат через Gradio API (`generate`), а не через прямой JSON `/generate` из Docker-версии.
После того как Space будет создан, нужно будет обновить тестовый Railway adapter, чтобы он вызывал Gradio queue API, передавал API token из Railway Secret и преобразовывал результат в `imageDataUrl`.
Не подключай к production Syrok AI до успешного теста.

## Модель и лицензия

По умолчанию используется Stable Diffusion 1.5. Перед публичным или коммерческим использованием проверь карточку модели, лицензию и ограничения её использования.
