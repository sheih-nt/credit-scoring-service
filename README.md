# Кредитный скоринг · практика 4

FastAPI-сервис оценивает вероятность серьёзной просрочки в течение двух лет по десяти признакам Give Me Some Credit. Класс `1` означает попадание в группу повышенного риска по порогу выбранной версии.

Проект следует структуре примера из RAR и использует обработку данных и логистическую регрессию из выполненного ноутбука практики 3. Сохранённый Pipeline последовательно заполняет пропуски медианой с индикаторами пропусков, масштабирует признаки и вычисляет вероятность при помощи логистической регрессии с балансировкой классов.

## Скачать проект

Нужны Git и Python 3.13. Docker для локального запуска и тестов не требуется.

```text
git clone https://github.com/sheih-nt/credit-scoring-service.git
cd credit-scoring-service
```

Git создаёт папку `credit-scoring-service` внутри каталога, из которого запущен `git clone`. Например, если запустить его из домашнего каталога Linux, проект окажется в `~/credit-scoring-service`. После `cd` команда `pwd` покажет полный путь.

### Linux

В папке проекта выполните:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8077
```

Пока сервер работает, откройте [страницу API](http://127.0.0.1:8077/docs) или выполните в другом терминале из той же папки:

```bash
curl --fail http://127.0.0.1:8077/health
.venv/bin/python smoke.py --version 1.1.0
```

### Windows (PowerShell)

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pytest -q
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8077
```

Две готовые версии модели входят в репозиторий в папке `artifacts/`. Для запуска и тестов `training.csv` не нужен. Для повторного обучения используйте отдельную копию с пустой папкой `artifacts/`, положите CSV в `data/training.csv` и запустите `python train.py` с Python из своего виртуального окружения. Можно указать другой CSV через `--data <путь>` или выбрать версию через `--version 1.1.0`.

## API и тесты

| Запрос | Результат |
| --- | --- |
| `GET /health` | Статус готовности и версия загруженной модели |
| `POST /predict` | Вероятность от 0 до 1, класс риска и версия |
| `GET /model-info` | Порог, признаки, версия, метрики и сведения о датасете |
| `GET /docs` | Интерактивная документация на `http://127.0.0.1:8077/docs` |

`POST /predict` принимает объект с десятью ключами из CSV. Для неизвестных значений `MonthlyIncome` и `NumberOfDependents` передайте `null`. Остальные значения обязательны. Невалидный запрос возвращает HTTP 422.

Во втором окне PowerShell из папки проекта выполните следующие команды.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q
& $py smoke.py --version 1.1.0
$cases = Get-Content artifacts/1.1.0/etalon.json -Raw | ConvertFrom-Json
$body = $cases[3].request | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8077/predict -Method Post -ContentType 'application/json' -Body $body
```

В каждом каталоге версии лежат `model.joblib` с полным Pipeline, `meta.json` с параметрами оценки и SHA-256 исходного CSV, а также `etalon.json` с пятью вымышленными профилями и ожидаемыми ответами.

## Метрики и откат

Из 150 000 строк удалены 609 дублей. Для обучения использованы 119 512 строк, для стратифицированной валидации 29 879. Порог 0,60 выбран на валидации в практике 3. В таблице приведены метрики на этой же выборке.

| Версия | Порог | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.0.0 | 0,50 | 0,1943 | 0,6548 | 0,2997 | 0,8038 |
| 1.1.0 | 0,60 | 0,3229 | 0,5080 | 0,3948 | 0,8038 |

Обе версии используют одинаковый обученный Pipeline. Чтобы выполнить локальный откат, остановите Uvicorn через Ctrl+C и запустите его с предыдущим комплектом артефактов.

На Linux для отката запустите сервер с предыдущей версией:

```bash
MODEL_VERSION=1.0.0 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8077
```

Во втором терминале проверьте версию командой `.venv/bin/python smoke.py --version 1.0.0`. Для возврата к версии 1.1.0 остановите сервер и повторите обычную команду запуска.

В PowerShell используйте:



```powershell
$env:MODEL_VERSION = '1.0.0'
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8077
```

Во втором окне запустите `& $py smoke.py --version 1.0.0` и повторите запрос с `$body`. Для этого профиля вероятность составляет примерно 0,550442. Класс меняется с `0` на `1`, а `/health` сообщает версию `1.0.0`. Чтобы вернуться к актуальной версии, задайте `$env:MODEL_VERSION = '1.1.0'` и перезапустите сервис.

## Docker

Команды для компьютера с запущенным Docker в режиме Linux-контейнеров. У каждого образа собственная версия модели. Для отката контейнер актуальной версии заменяется контейнером предыдущей версии.

```powershell
docker build --build-arg MODEL_VERSION=1.0.0 -t credit-scoring-service:1.0.0 .
docker build --build-arg MODEL_VERSION=1.1.0 -t credit-scoring-service:1.1.0 .
docker run --rm -d --name credit-scoring-current -p 127.0.0.1:8078:8077 credit-scoring-service:1.1.0
# Дождитесь статуса healthy в docker ps.
& $py smoke.py --url http://127.0.0.1:8078 --version 1.1.0
docker stop credit-scoring-current
docker run --rm -d --name credit-scoring-rollback -p 127.0.0.1:8078:8077 credit-scoring-service:1.0.0
# Дождитесь статуса healthy в docker ps.
& $py smoke.py --url http://127.0.0.1:8078 --version 1.0.0
docker stop credit-scoring-rollback
```

## Чек-лист практики

| № | Что сделано |
| --- | --- |
| 1 | Созданы `app/`, `tests/`, `data/`, `artifacts/`. |
| 2 | Версии зависимостей указаны в `requirements.txt`. |
| 3 | Команда `python train.py` обучает модель на `data/training.csv`. |
| 4 | Полный Pipeline сохранён в `model.joblib`. |
| 5 | `meta.json` содержит версию, сведения о CSV и метрики. |
| 6 | `etalon.json` содержит пять эталонов на версию. |
| 7 | `/health` показывает версию модели. |
| 8 | `/predict` возвращает вероятность и класс. |
| 9 | Невалидный запрос возвращает 422. |
| 10 | `/model-info` возвращает метаданные версии. |
| 11 | Тесты покрывают корректные и невалидные запросы, артефакты и откат. |
| 12 | Тесты запускаются одной командой `python -m pytest -q`. |
| 13 | Dockerfile и команды сборки и запуска готовы. Для фактического запуска нужен Docker. |
| 14 | `smoke.py` проверяет контейнер теми же эталонами, что локальный сервис. Проверка в контейнере ожидает Docker. |
| 15 | Откат проверяется тестом и повторным запуском сервиса с версией 1.0.0. |
