# Content Revision Control

Система подготовки проверяемых локальных правок русскоязычного конспекта по линейной алгебре и матричным вычислениям. Методист выбирает фрагменты в PDF, вводит замечание и получает предложение правки, объяснение отсутствия дефекта или запрос на ручное решение. Правки применяются только после Approve.

Учебный проект курса LLM System Engineering. Автор: Дарья Шебалкова, БПМИ245.

[Дизайн-док](./design_doc.md) · [Архитектурные решения](./adr/README.md) · [Eval](./eval/manifest.json) ·  [Презентация проекта](./Content_Revision_Control.pdf)

## Архитектура

HTML/CSS/JavaScript → FastAPI → очередь `jobs` в PostgreSQL → Python worker → поиск E5-small/pgvector → Mistral 5 Flash через Гласна API → проверка патча и сборка PDF. Допускается не более одного повтора модели на допоиск или исправление формата. Версия материала переключается после подготовки PDF, привязок и индекса.

- `src/` — API, worker, поиск, оркестратор, проверки, история и публикация.
- `web/` — локальный интерфейс методиста.
- `data/` и `storage/` — исходник и версионные артефакты.
- `fragmentation.py`, `load_retrieval_corpus.py` — структурная нарезка и загрузка поискового корпуса.
- `prompts/` — инструкция и JSON Schema.
- `db/migrations/` — таблицы запросов, очереди и истории.
- `eval/`, `results/`, `tests/` — оценка, результаты и тесты.
- `infra/langfuse/` — локальный Compose наблюдаемости.

## Установка

Проверявшаяся рабочая среда — Ubuntu/WSL, Python 3.12, Docker Compose, CPU. Для сборки нужен TeX Live с latexmk, pdflatex и SyncTeX. Команды ниже рассчитаны на запуск из корня репозитория.

```bash
git clone https://github.com/darya-sheb/content-revision-control.git
cd content-revision-control

sudo apt-get update
sudo apt-get install -y python3-venv latexmk texlive-latex-extra \
  texlive-fonts-recommended texlive-lang-cyrillic texlive-science

python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` фиксирует зависимости использованного окружения. Установка в полностью чистом окружении отдельно не проверялась. Первый запуск загрузит E5-small и токенизатор с Hugging Face; для этого нужен доступ к сети.

## База данных и исходная версия

В новом терминале активируй окружение и задай пароль. Для существующей БД используйте её прежний пароль, а не новый.

```bash
read -rsp 'PostgreSQL password: ' CRC_POSTGRES_PASSWORD; echo
export CRC_POSTGRES_PASSWORD

docker compose -f compose.postgres.yaml up -d --wait

docker compose -f compose.postgres.yaml exec -T db \
  psql -U crc -d content_revision -v ON_ERROR_STOP=1 \
  -c 'CREATE EXTENSION IF NOT EXISTS vector;'
```

Только при развёртывании новой базы загрузите каталог и индекс, выполните миграции и зарегистрируйте сохранённую базовую версию 1:

```bash
python load_retrieval_corpus.py fragments-v1.jsonl
python eval_pgvector.py --models e5 --out results/retrieval-bootstrap.json

for f in db/migrations/*.sql; do
  docker compose -f compose.postgres.yaml exec -T db \
    psql -U crc -d content_revision -v ON_ERROR_STOP=1 < "$f" || break
done

python src/storage_cli.py register-base \
  --baseline storage/documents/matcompbook_corpus/v1 \
  --map storage/documents/matcompbook_corpus/v1/fragment-map.json

python src/storage_cli.py list
```

В репозитории сохранены исходный каталог и артефакты v1 с картой tagged-v4 для воспроизводимого eval. На действующей БД эти шаги заново не выполняются. Если старая БД использует прежние карты, закройте ожидающие решения патчи и остановите worker; затем выполните `PYTHONPATH=src:. python src/remap_cli.py` (dry run), после проверки — ту же команду с `--apply`. Исходники и PDF не меняются. Для проверки алгоритма структурной нарезки можно сформировать отдельный файл, не подменяя уже зарегистрированную версию:

```bash
python fragmentation.py data/matcompbook_corpus.tex /tmp/fragments-check.jsonl
```

## Запуск приложения

В первом терминале с активной venv и экспортированным `CRC_POSTGRES_PASSWORD`:

```bash
read -rsp 'Glasna API key: ' GLASNA_API_KEY; echo
export GLASNA_API_KEY
PYTHONPATH=src:. python src/worker.py --local-build
```

Во втором терминале также активируйте venv и задайте тот же пароль базы:

```bash
PYTHONPATH=src:. python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Откройте [http://127.0.0.1:8000](http://127.0.0.1:8000). Выберите один или несколько фрагментов, введите замечание, отправьте запрос и дождитесь результата. При наличии проверенной правки просмотрите PDF/diff и выберите Approve, Reject или Request changes. При необходимости уточните замечание. История и список версий доступны в интерфейсе. Для проверки можно использовать вопрос о матрице сингулярных чисел на странице 28: ожидаемый исход зависит от текущей версии конспекта.

## Наблюдаемость

Установленный Langfuse локальный, регистрация в Cloud не нужна; Compose хранится в `infra/langfuse/docker-compose.yml`. В нём используется SeaweedFS вместо недоступного образа Chainguard MinIO. Секреты не входят в репозиторий. Для новой локальной установки создайте `infra/langfuse/.env` следующей командой (не перезаписывайте уже существующий файл):

```bash
cd infra/langfuse
if [ ! -f .env ]; then
  umask 077
  PG=$(openssl rand -hex 16)
  S3=$(openssl rand -hex 16)
  cat > .env <<ENV
NEXTAUTH_URL=http://localhost:3000
NEXTAUTH_SECRET=$(openssl rand -hex 32)
SALT=$(openssl rand -hex 16)
ENCRYPTION_KEY=$(openssl rand -hex 32)
DATABASE_URL=postgresql://postgres:${PG}@postgres:5432/postgres
POSTGRES_PASSWORD=${PG}
CLICKHOUSE_PASSWORD=$(openssl rand -hex 16)
REDIS_AUTH=$(openssl rand -hex 16)
MINIO_ROOT_PASSWORD=${S3}
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=${S3}
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=${S3}
LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY=${S3}
LANGFUSE_INIT_ORG_ID=crc-org
LANGFUSE_INIT_ORG_NAME=CRC
LANGFUSE_INIT_PROJECT_ID=crc-project
LANGFUSE_INIT_PROJECT_NAME=content-revision-control
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(openssl rand -hex 16)
LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(openssl rand -hex 32)
LANGFUSE_INIT_USER_EMAIL=darya@example.com
LANGFUSE_INIT_USER_NAME=Darya
LANGFUSE_INIT_USER_PASSWORD=$(openssl rand -hex 12)
ENV
fi

docker compose --parallel 1 pull langfuse-web langfuse-worker postgres redis clickhouse minio
docker compose up -d langfuse-web langfuse-worker
docker compose ps
curl http://localhost:3000/api/public/health
cd ../..
```

Войдите на [http://localhost:3000](http://localhost:3000) с локальным email и паролем из `.env`. Для действующей установки, созданной в отдельном каталоге `~/langfuse`, используйте её настройки вместо нового развёртывания.

В терминале, из которого запускается worker или eval, экспортируйте только ключи Langfuse (не импортируйте его DATABASE_URL в приложение):

```bash
export LANGFUSE_PUBLIC_KEY="$(sed -n 's/^LANGFUSE_INIT_PROJECT_PUBLIC_KEY=//p' infra/langfuse/.env)"
export LANGFUSE_SECRET_KEY="$(sed -n 's/^LANGFUSE_INIT_PROJECT_SECRET_KEY=//p' infra/langfuse/.env)"
export LANGFUSE_HOST=http://localhost:3000
export LANGFUSE_BASE_URL="$LANGFUSE_HOST"
python -c "from langfuse import get_client; print(get_client().auth_check())"
```

При наличии уже зарегистрированного `crc-revision` задайте номер версии из Prompt Management: `export LANGFUSE_PROMPT_VERSION=1` (замените на фактическое значение). Для первой регистрации:

```bash
export LANGFUSE_PROMPT_VERSION=$(python - <<'PY'
import json
from pathlib import Path
from langfuse import get_client
config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
prompt = get_client().create_prompt(
    name="crc-revision", type="text", prompt=config["instructions"]
)
print(prompt.version)
PY
)
```

Без ключей Langfuse приложение продолжает работу. Для демонстрации live-трейса отправьте замечание через интерфейс (например, опечатка в дистрибутивности на странице 32 базовой версии). Исторический импорт выполняйте один раз: длительность импорта не является задержкой системы.

## Тесты и eval

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

Сравнение E5, BGE и RoSBERTa и способов поиска (при первом запуске загружаются веса моделей):

```bash
python eval_pgvector.py --models e5 bge rosberta
python eval_bm25_rrf.py
python eval_bm25_rrf.py --e5-weight 2 --out results/retrieval-rrf-2to1.json
python eval_bm25_rrf.py \
  --inputs eval/inputs/retrieval-inputs-holdout-v1.jsonl \
  --gold eval/golden/retrieval-gold-holdout-v1.json \
  --out results/retrieval-holdout.json
```

Полный прогон на 64 кейсах (27 реальных, 37 синтетических), три режима. Требует работающей БД и GLASNA_API_KEY, расходует деньги на API. Не запускайте поверх уже измеренного результата при изменении конфигурации:

```bash
PYTHONPATH=src:. python eval/run_full_eval.py \
  --out results/full-eval/reproduction
```

Один пример:

```bash
PYTHONPATH=src:. python eval/run_full_eval.py \
  --cases R-018 --modes system --out results/full-eval/live-check
```

Повтор на отложенной части (платный):

```bash
PYTHONPATH=src:. python eval/run_full_eval.py --split holdout \
  --modes system target_only rules --out results/full-eval/reproduction-holdout
```

Проверки на сохранённых артефактах без LLM:

```bash
PYTHONPATH=src:. python eval/replay_v4.py results/full-eval/final-v4-run1 \
  --out results/diagnostics/trace-replay.csv

PYTHONPATH=src:. python eval/replay_pdf_bounds.py \
  results/full-eval/final-v4-run1 results/full-eval/final-v4-run2-holdout \
  --out results/diagnostics/pdf-bounds-replay.csv
```

Импорт исторических трейсов и публикация метрик (нужен Langfuse, не LLM):

```bash
PYTHONPATH=src:. python eval/import_v4_traces.py \
  results/full-eval/final-v4-run1 results/full-eval/final-v4-run2-holdout \
  --out results/observability/v4-traces.csv

PYTHONPATH=src:. python eval/publish_v4_sli.py \
  results/full-eval/final-v4-run1 results/full-eval/final-v4-run2-holdout \
  --traces results/observability/v4-traces.csv \
  --out results/observability/v4-sli.csv
```

## Результаты

53 теста пройдены. Полный eval — 64 кейса × 3 режима, повтор — 24 holdout-кейса × 3. Правильных исходов в первом прогоне: rules 19/64, target_only 41/64, system 41/64. Последующий offline replay проверки границ отклонил 16/60 ранее принятых PDF. RAG не показал устойчивого преимущества; целевые SLO достигнуты не полностью.
Реплей оркестратора — 4/4 сценария без вызовов LLM. Проверка границ PDF воспроизведена на 60 сохранённых предпросмотрах.
[Протокол и результаты](./eval/results/reports/final-v4.md) · [Дашборд](./results/observability/dashboard-01-metrics.webp) · [Live-трейс](./results/observability/demo-03-live-trace.webp) · [Предпросмотр](./results/observability/demo-02-preview.webp) · [Откат](./results/observability/demo-07-rollback.webp).

## Ограничения

MVP запускается локально и не предназначен для доступа из сети без аутентификации и проверки прав. В нём нет полной автоматической обезличивающей обработки произвольных пользовательских замечаний. Проверенная привязка требуется для любого изменяемого блока, а математическую корректность и сохранение вёрстки оценивает методист. Разделение и объединение блоков при публикации пока не поддерживаются. Полный production e2e, TTFT, нагрузка, независимая разметка и фактический north-star пилота ещё не измерены.
