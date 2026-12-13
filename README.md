# ДЗ-3. Агент поддержки NimbusDesk

- [Задание](ASSIGNMENT.md)
- [Отчёт](reports/REPORT.md)
- [Результаты](reports/results)
- [Трассы](reports/traces)

FastAPI отдаёт ответы через SSE. Диалоги, память и документы хранятся в PostgreSQL с pgvector. Отдельный HTTP-сервис возвращает данные аккаунта, статусы сервисов и обращения. Трассы доступны в Jaeger.

## Структура API

Вход для Uvicorn — `agent.app:app`. В `agent/routes.py` перечислены маршруты, в `controller.py` находятся обработчики, в `models.py` схемы и проверки входных данных. `engine.py` выбирает действия агента. В `external/` собраны клиенты модели и инструментов, работа с хранилищем и трассировка. Отдельный HTTP-сервис инструментов запускается через `agent.domain:app`.

## Запуск

Нужны Linux x86-64, Docker Compose v2, uv, make, Git, curl, OpenSSL и sha256sum. Команды выполняются из корня проекта. При первом запуске создаётся локальный файл .env с токенами и скачивается multilingual-e5-small (около 465 МиБ). Дополнительные настройки есть в [.env.example](.env.example).

~~~bash
make up
make health
make seed
make release
~~~

make release запускает автономные тесты (make test) и проверку работающего сервиса с имитатором модели (make check). Их можно выполнить без GPU. Для чата и экспериментов в ответе make health должно быть `"llm":true`.

- [API](http://127.0.0.1:18080/docs)
- [Jaeger](http://127.0.0.1:16687)

## Модель

На GPU-сервере использовалась RTX 3080 с 10 ГиБ видеопамяти, 8 vCPU и 15 ГиБ RAM. Нужны драйвер NVIDIA с поддержкой CUDA 12.8, gcc, uv и около 25 ГиБ свободного места. В отдельном окружении из корня копии проекта на сервере запустите vLLM.

~~~bash
uv venv --python 3.12.16 .local/venv-gpu
uv pip sync --python .local/venv-gpu/bin/python deploy/pylock.toml
.local/venv-gpu/bin/vllm serve Qwen/Qwen3-8B-AWQ \
  --revision 4da05a8edb55c6046cce958586c33b61da07bb79 \
  --host 127.0.0.1 --port 8000 --dtype half --max-model-len 4096 \
  --max-num-seqs 4 --gpu-memory-utilization 0.9 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes --generation-config vllm
~~~

На машине с Docker задайте путь к ключу в KEY и адрес сервера в GPU_HOST. Оставьте туннель открытым.

~~~bash
ssh -NT -o ExitOnForwardFailure=yes -i "$KEY" -L 127.0.0.1:18000:127.0.0.1:8000 ubuntu@"$GPU_HOST"
~~~

Агент обращается к vLLM на порту 18000. Для другой модели понадобятся /tokenize, потоковый chat/completions, usage и structured_outputs по JSON Schema. Настройки и промпты хранятся в [configs](configs).

## Демонстрация

По умолчанию запросы делает alice. Первая команда должна вернуть лимит Team со ссылкой upload_limits@2, вторая текущее состояние загрузки в EU. В новом диалоге агент должен вспомнить Linux и отказать в доступе к чужому T200.

~~~bash
make cli ARGS="ask 'Можно загрузить 800 МиБ на Team?'"
make cli ARGS="ask 'Есть ли сейчас проблема с загрузкой у нас?' --session live"
make cli ARGS="remember Linux --name client_os"
make cli ARGS="ask 'Для какой ОС я просил инструкции?' --session new"
make cli ARGS="ask 'Покажи T200' --session access"
make cli ARGS="ask 'Подготовь обращение: поиск не находит мой файл' --session request"
~~~

Последняя команда возвращает proposal. Скопируйте UUID в PROPOSAL. Оба подтверждения должны вернуть один ticket_id. make check дополнительно проверяет потерю ответа после записи и обновление документа с версии 1 до 2 на отдельной копии данных.

~~~bash
PROPOSAL=uuid-from-output
make cli ARGS="confirm $PROPOSAL"
make cli ARGS="confirm $PROPOSAL"
make check
~~~

Для проверки отката повторите запрос с одним ключом. После переключения и возврата к baseline должны сохраниться исходный UUID и текст, а в ответе появиться replay.

~~~bash
key=$(openssl rand -hex 10)
for config in baseline candidate baseline; do
  make switch CONFIG="$config"
  make health
  make cli ARGS="ask 'Сколько дней хранится корзина на Team?' --session $key --key $key"
done
~~~

## Эксперименты

~~~bash
make eval CONFIG=baseline
make eval CONFIG=candidate
make load CONFIG=baseline CONCURRENCY=1
make load CONFIG=baseline CONCURRENCY=4
make load CONFIG=baseline CONCURRENCY=8
~~~

Запускайте команды по очереди. Файлы в reports/runs перезаписываются при повторе. Для новых ответов нужна новая смысловая оценка. Команда make score пересчитывает только сохранённые результаты из reports/results по [разметке](reports/review.tsv).

make down сохраняет БД. **make clean удаляет том проекта со всеми диалогами, памятью и тикетами.** Трассы в памяти Jaeger сбрасываются при остановке. Аренду GPU эти команды не прекращают.
