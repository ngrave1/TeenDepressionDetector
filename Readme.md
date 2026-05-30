# TeenDepressionDetector

Проект для выявления риска депрессии у подростков на основе данных об образе жизни (сон, соцсети, физическая активность, уровень стресса и др.).  
Полный цикл: предобработка данных, обучение модели, сохранение артефактов и микросервис на FastAPI с Docker.

## Особенности

- Сильный дисбаланс классов (депрессия — ~5% выборки)  
- Подбор гиперпараметров логистической регрессии по F-beta мере (Recall важнее Precision)  
- Автоматическая балансировка весов классов 
- REST API с Pydantic-валидацией входных данных  
- Лёгкая контейнеризация через Docker

## Модель

Использована **LogisticRegression** из scikit-learn.  
Оптимизирована с помощью `GridSearchCV` по метрике **F-beta** (β=2), что даёт приоритет полноте (Recall) — важно не пропустить подростка с депрессией.  
При необходимости порог вероятности можно сдвинуть в API для дополнительного повышения Recall.

### Метрики на тестовой выборке

| Метрика   | Значение |
|-----------|----------|
| Accuracy  | 0.9875   |
| Precision | 1.0000   |
| Recall    | 0.5000   |
| F1        | 0.6667   |
| ROC AUC   | 0.9943   |

> **Важно:** Низкий Recall обусловлен экстремальным дисбалансом (6 положительных примеров из 240). Модель осторожна, но правильно определяет половину случаев. Для увеличения Recall можно снизить порог (например, до 0.3) — это делается в API.

## Структура проекта

```
.
├── main.py                  # FastAPI приложение и lifespan
├── router.py                # Роутер с эндпоинтами /health и /predict
├── fastapi_schemes.py       # Pydantic-схема PredictionDTO
├── transform.py             # Преобразование сырых данных в признаки модели
├── tools.py                 # Глобальный словарь для хранения модели и препроцессора
├── mental_ai.py             # Скрипт обучения модели
├── models/                  # Сохранённая модель (model.joblib)
├── preprocessors/           # Сохранённый ColumnTransformer (preprocessor.joblib)
├── Dockerfile               # Сборка контейнера
├── pyproject.toml           # Зависимости (uv)
├── uv.lock                  # Lock-файл
├── Teen_Mental_Health_Dataset.csv  # Исходные данные
└── README.md
```

## Технологии

- **Python 3.10+**
- **scikit-learn** – модель, препроцессинг, подбор параметров
- **FastAPI** – веб-фреймворк
- **Pydantic** – валидация запросов
- **Joblib** – сериализация модели и препроцессора
- **Pandas, NumPy, Matplotlib, Seaborn** – анализ и визуализация
- **uv** – менеджер зависимостей (можно заменить на pip)
- **Docker** – контейнеризация

## Быстрый старт

### 1. Клонирование репозитория

```bash
git clone https://github.com/your-username/TeenMindCheck.git
cd TeenMindCheck
```

### 2. Установка зависимостей

#### Через uv
```bash
uv sync
```

#### Через pip (если нет uv)
```bash
pip install -r requirements.txt
```

### 3. Запуск обучения (опционально)

Если нужно переобучить модель:

```bash
uv run mental_ai.py
```

После выполнения обновятся файлы в `models/` и `preprocessors/`.

### 4. Запуск API локально

```bash
uvicorn main:app --reload
```

Сервис поднимется на `http://127.0.0.1:8000`.  
Документация Swagger: `http://127.0.0.1:8000/docs`.

### 5. Запуск через Docker

Сборка образа:

```bash
docker build -t teen-mind-check .
```

Запуск контейнера:

```bash
docker run -p 8000:8000 teen-mind-check
```

## Пример запроса к API

**POST /predict**

```json
{
  "age": 16,
  "gender": "male",
  "daily_social_media_hours": 7.6,
  "platform_usage": "Both",
  "sleep_hours": 4.0,
  "screen_time_before_sleep": 3.0,
  "academic_performance": 2.7,
  "physical_activity": 3.2,
  "social_interaction_level": "medium",
  "stress_level": 8,
  "anxiety_level": 6,
  "addiction_level": 4
}
```

Ответ:

```json
{
  "prediction": 1,
  "probability": 0.8734
}
```

Где `prediction` — класс (1 = риск депрессии), `probability` — уверенность модели.

## данные

Используется датасет **Teen Mental Health Dataset**, содержащий 1200 записей с атрибутами: возраст, пол, часы в соцсетях, платформа, сон, экранное время, успеваемость, физическая активность, уровень социального взаимодействия, стресс, тревожность, уровень зависимости и целевая метка — наличие депрессии.

Перед обучением категориальные признаки кодируются (one-hot), числовые масштабируются (`StandardScaler`). Признаки `age`, `gender`, `platform_usage` и `social_interaction_level` в финальную модель не входят — только созданные на их основе индикаторные переменные.

<h3>Корреляционная матрица признаков</h3>
<img src="figs_mental/matrix_corr.png" alt="Корреляции" width="700"/>

<h3>ROC-кривая на тестовой выборке</h3>
<img src="figs_mental/roc_curve.png" alt="ROC AUC" width="500"/>

<h3>Матрица ошибок</h3>
<img src="figs_mental/conf_matrx.png" alt="Confusion Matrix" width="400"/>

## Настройка порога

По умолчанию используется порог 0.5. Чтобы повысить Recall, в коде `router.py` можно изменить строку:

```python
pred = int(y_proba >= 0.3)
```
```
