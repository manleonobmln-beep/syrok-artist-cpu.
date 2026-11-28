
# Syrok Artist CPU

Бесплатный тестовый генератор изображений на CPU.

## Технологии
- Python 3.11
- FastAPI
- PyTorch
- Diffusers
- Stable Diffusion

## Запуск

Установить зависимости:

pip install -r requirements.txt

Запустить сервер:

uvicorn app:app --host 0.0.0.0 --port 8000

## API

Проверка состояния:

GET /artist/status

Генерация изображения:

POST /artist/generate

Пример JSON:

{
  "prompt": "A beautiful anime landscape",
  "width": 512,
  "height": 512,
  "seed": 1234
}

Для защиты API можно задать переменную ARTIST_MODEL_TOKEN.

Заголовок авторизации:

Authorization: Bearer YOUR_TOKEN

## Важно

- Сервер использует CPU, GPU не требуется.
- Генерация может занимать много времени.
- Модель загружается при первом запросе.
- Не публикуйте секретный API-токен.
- Это тестовый проект, перед публичным использованием нужно проверить работоспособность и лицензию модели.
- 
