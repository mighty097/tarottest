# Jane Austen Tarot — история модельных экспериментов и план улучшений

**Срез: 20 декабря 2026 года.** Подробная техническая сводка для следующего агента. Это исследовательский документ, не спецификация и не разрешение на внедрение всех предложений.

## 0. Главный вывод

Проект прошёл путь от Telegram-сервиса с локальной Ollama-моделью до экспериментального конвейера с BGE-M3 retrieval, отдельными литературными evidence, детерминированными numeric checks и независимым сюжетным аудитом.

Benchmark показал: **проблема не только в модели**. Генератору поручено одновременно читать до 11 карт, учитывать позиции и перевёрнутость, строить межкарточную логику, считать числа, трактовать литературные сюжеты, писать цельный текст и соблюдать лимит. Затем несколько последовательных вызовов пытаются исправить результат. Это дорого и не гарантирует корректности.

На сложном 11-карточном тесте Magnitude Qwen3.5 4B быстрее Ollama Qwen3.5 9B + Gemma4 12B примерно в 1,85 раза (177,91 против 329,88 секунды), но обе системы провалили часть проверок. Magnitude — лучший кандидат по latency среди проверенных конфигураций, но не production default.

**Рекомендация:** сначала изменить архитектуру задачи, затем устраивать новый большой benchmark. Код должен отвечать за факты, арифметику, позиции, источники, длину и безопасность. Модель — за интерпретацию и язык.

## 1. Рабочие копии и ограничения

**Обычная версия:** `~/Projects/jane_austen_tarot_dataset`. Это исходная копия, её не менять.

**Экспериментальная версия:** `~/Projects/jane_austen_tarot_dataset_experiment_20261220`. Все новые изменения, тесты и эксперименты — только здесь.

Обязательные ограничения:
- Не выполнять reset, clean, rebase, amend, merge или переписывание истории.
- Не удалять и не затирать staged, unstaged и untracked состояние.
- Не делать commit/push без отдельного разрешения.
- Не редактировать авторитетную `docs/SPEC.md`, если она есть.
- Не развивать замороженный `teacher/`, если он есть.
- Не создавать реальные пользовательские SQLite DB/резервные копии для тестов; использовать временную пустую БД.
- Не скачивать модели без отдельного согласования.
- Не отправлять реальные пользовательские расклады в облако без явного согласия.
- Auto-send остаётся выключенным, пока есть непроверенные flags.

На момент отчёта обе копии — `No commits yet on main`, исходные 66 staged additions. В экспериментальной копии дополнительно сохранены staged+unstaged изменения и untracked-файлы. В исходной копии незастейдженного diff нет. Сравнение `data/cards.jsonl` показало отсутствие различий. Экспериментальная копия не является чистым checkout: перед любой правкой снова проверять `git status --short --branch` и актуальный diff.

## 2. Проект и обычная версия

### Датасет
Jane Austen Tarot (Diane Wilkes, Lola Airaghi, Lo Scarabeo), структура RWS.

| Состав | Количество |
|---|---:|
| Все карты | 78 |
| Старшие арканы | 22 |
| Младшие арканы | 56 |
| Расклады | 25 |
| Документы knowledge base | 113 |
| Правила чтения | 10 |
| Документированные сцены по deck_info | 22 Major + 16 Court + 7 pip |

Основные файлы:
- `data/cards.jsonl`: ID, масть, ранг, номер, прямое/перевёрнутое значение, ключевые слова, любовь/работа/совет, соответствия, Austen attribution.
- `data/spreads.jsonl`: 25 раскладов, позиции и подсказки.
- `data/knowledge_base.jsonl`: 78 карт + 25 раскладов + 10 правил.
- `data/system_prompt_ru.md`: инструкция модели.
- `data/deck_info.json`: метаданные и источники.
- `src/`: исходные данные и сборщик JSONL.
- `rag_demo.py`: демонстрация RAG/Ollama.

Значения карт в dataset — авторские формулировки по RWS-традиции, не дословные цитаты из руководства Diane Wilkes.

### Обычная версия приложения
FastAPI backend, API routes/security/states; SQLAlchemy/Alembic и SQLite; очередь jobs и worker; Telegram bot; React/TypeScript/Vite Mini App; Mock engine; Ollama client и генерация трактовки; базовая проверка структуры расклада и покрытия карт; кризисные ограничения, retention, invite-only/whitelist и лимиты.

Обычная версия содержит базовый pipeline. Полный экспериментальный story-evidence/numeric validator появился позднее в тестовой копии.

### Не смешивать четыре сущности
1. Сцена на карте — атрибуция иллюстрации колоды.
2. Факт романа — утверждение, подтверждаемое первичным текстом.
3. Интерпретация Таро — символическая аналогия, не литературный факт.
4. Связь карт из одного романа — не доказательство прямой встречи героев или общего эпизода.

Их смешение было источником литературных галлюцинаций.

## 3. Что сделано в экспериментальной версии

### Изменённые файлы
`.env.example`, `README.md`, `app/core/config.py`, `app/services/ollama.py`, `app/services/validation.py`, `data/decks/README.md`, `tests/test_validation.py`.

### Добавленные файлы
`app/services/reading_validation.py`, `app/services/story_evidence.py`, `data/story_evidence.jsonl`, `tests/test_story_evidence.py`, `HANDOFF_TO_MAIN_2026-12-20.md`, этот документ.

Создан embedding cache `data/.cache/knowledge_vectors.npz` (~437 KB). Это кэш знаний, не пользовательская DB.

### Конфигурация
Добавлены/уточнены writer model, отдельная audit model, BGE-M3 embedding model, timeout/retries, temperature, token/character limits. Исторический стек: Qwen3.5:9b writer + Gemma4:12b auditor + BGE-M3. `MOCK_LLM=1`, `AUTO_SEND=0`; production default намеренно не менялся на Magnitude.

### Story evidence
`story_evidence.py`:
- связывает факты с точными card IDs;
- хранит групповые факты на уровне полного набора карт;
- проверяет совпадение романа, ID и HTTPS-источников;
- отделяет карточную атрибуцию от факта первичного текста;
- не позволяет считать карты из разных романов единым эпизодом;
- добавляет канонический литературный блок кодом, а не свободной генерацией.

Четыре текущие записи `data/story_evidence.jsonl`:
1. Уильям Прайс служит на флоте, назначен вторым лейтенантом — `candles_03`, «Мэнсфилд-парк», глава XXXI.
2. Спор Сьюзен Прайс о серебряном ноже — `candles_02`, «Мэнсфилд-парк», глава 38 и Project Gutenberg.
3. Родство Уильяма и Сьюзен Прайс — групповой факт `candles_03` + `candles_02`.
4. Полковник Брэндон предлагает Эдварду Феррарсу приход в Делэфорде — `coins_lord`, «Разум и чувства».

Это не полный корпус сюжетных фактов. Многие сцены атрибутированы в cards.jsonl, но не имеют отдельной curated-записи первичного текста.

### Numeric validator
`reading_validation.py` проверяет числовые утверждения по реальным картам: ложное количество карт одного номера; числа словами и в кавычках; «число N повторяется»; необоснованные мотивы/преобладание; «повторяющиеся тройки»; «дублирование числа N»; несколько чисел в одной конструкции («дублирование числа 3 и числа 4»).

Правило dataset: усиленный числовой мотив — три и более младших числовых карты одного номера. Две карты можно нейтрально назвать парой, но не усиленным/доминирующим мотивом.

### Изменения pipeline и валидации
Story facts включены в retrieval corpus; story docs фильтруются по реально выпавшим картам и точным группам; добавлен lexical fallback; embeddings кешируются в NPZ; BGE-M3 используется для русского semantic retrieval; добавлен structured story audit; исправленный текст проходит повторную проверку; если repair не проходит — остаётся исходный draft; отрицательное упоминание («Солнце здесь отсутствует») не считается появлением выпавшей карты; добавлена проверка неподтверждённых имён романов/персонажей в свободном тексте.

## 4. Теории, которые уже проверяли

**«Большая модель автоматически лучше».** Проверяли Qwen4 35B-A3B IQ2_S через Magnitude и Gemma4 12B как writer. На M1 Pro 16 GB Qwen4 был медленным и чувствительным к свободной памяти; Gemma4 12B как writer оказался медленнее Qwen9B и дал больше проблем с длиной/story flags. Большой размер не гарантирует пригодность.

**«RAG устранит выдуманные литературные факты».** BGE-M3 находил targeted facts (нож Сьюзен, служба Уильяма, предложение Брэндона). Общие вопросы не всегда извлекали нужный факт. Поэтому story facts стали привязываться к выбранным картам детерминированно, а не только по семантическому сходству.

**«Независимый аудитор предотвратит литературные ошибки».** Проверяли Qwen writer + Gemma auditor и обратный стек. Structured audit полезен, но не гарантирует correctness, увеличивает число последовательных вызовов и время. Архитектурно проще не просить writer пересказывать роман.

**«Достаточно усилить system prompt».** Не подтвердилось. Модели продолжали называть две Тройки «повторяющимися», заявляли повторение Четвёрки, пропускали карты и превышали лимит. Инструкции нужны, но должны дополняться вычислениями и проверками кода.

**«Повторная генерация всё исправит».** До трёх writer attempts + audit + repair не гарантировали исправление. Repair может повторить ту же ошибку, а полная перепись создаёт новые регрессии. Нужен targeted repair одного поля/позиции.

**«Можно бесконечно расширять regex».** Regex ловит известные паттерны, но не все перефразировки. Числа, карты и позиции нужно вычислять и отдавать структурированно; regex — защитный слой, не главный semantic judge.

**«Чем больше контекста, тем точнее».** На 11 картах модель получала около 9,3–11,1K prompt tokens, но всё равно ошибалась. Большой prompt увеличивает prefill и может провоцировать ассоциации. Нужен компактный контекст, содержащий только нужные факты.

## 5. Хронология и результаты benchmark

Все времена — end-to-end для конкретного pipeline, не чистая скорость модели. Warm/cold, модели, prompts и количество вызовов различаются.

### BGE-M3 + Qwen/Gemma, короткий PPF
Qwen3.5:9b writer + Gemma4:12b auditor + BGE-M3; три карты, связанные с сюжетными facts; около 97,5 с; итоговые flags пустые; off-spread plot names в свободном тексте не было; литературные сведения добавлялись отдельно. Это smoke-test, не доказательство качества на 7–11 картах.

### Qwen4 35B-A3B через Magnitude
| Сценарий | Время | Результат |
|---|---:|---|
| 7 карт + уточнение | 461,56 с | Покрытие 7/7, но ложный мотив двух Троек |
| 11 карт + уточнение | 467,63 с | Покрытие 11/11, медленно и с flags |
| 11 карт, 16K context retry | Ошибка | 503 insufficient_memory примерно через 417 с |

Вывод: не интерактивный default для M1 Pro 16 GB.

### Первые Ollama 11-card Tree of Life тесты
| Writer | Auditor | Время | Вывод |
|---|---|---:|---|
| Qwen3.5:9b | Gemma4:12b | 260,13 с | 11/11, ложный числовой мотив остался после repair |
| Gemma4:12b | Qwen3.5:9b | 324,63 с | 11/11, numeric guard чист, но текст/story flags и высокая latency |

После этого исправлялись post-repair validation, stale flags, отрицательные упоминания карт и фильтрация story evidence.

### Финальное сравнение 7 карт
Seven-card Pyramid + clarifier: `candles_03`, `coins_04` reversed, `quills_03`, `coins_lady`, `maj_18_moon` reversed, `coins_08`, `coins_lord`.

| Конфигурация | Время | Calls | Результат |
|---|---:|---:|---|
| Magnitude Qwen3.5 4B Q4 | 107,46 с | 6 | 7/7, чистые numeric/story draft checks, 4 evidence warnings |
| Ollama Qwen3.5:9b + Gemma4:12b | 243,42 с | 5 | 7/7, чистые numeric/story draft checks, 4 evidence warnings |
| Ollama Gemma4:12b + Qwen3.5:9b | 437,72 с | 6 | 7/7, length/story/repair flags |

Magnitude был быстрее примерно в 2,26 раза. Но он был warm после предыдущего прогона; размеры/роли моделей различались. Это не изолированное сравнение provider engine.

Нечистые ранние результаты: Magnitude 192,90 с — «три карты с числом 3» при двух фактических; Magnitude 107,68 с — длина и литературные имена, repair не прошёл; Ollama Qwen9B 187,02 с до расширенного guard — ложные «четыре карты с числом три».

### Финальный 11-card стресс-тест
Tree of Life, 10 позиций + clarifier, четыре reversed. Вопрос о смене профессионального направления без потери финансовой устойчивости и отношений.

Карты:
1. Верховная Жрица — `maj_02_high_priestess`, прямая.
2. Маг — `maj_01_magician`, reversed.
3. Четвёрка Монет — `coins_04`, reversed.
4. Тройка Подсвечников — `candles_03`, прямая.
5. Тройка Перьев — `quills_03`, reversed.
6. Леди Монет — `coins_lady`, прямая.
7. Луна — `maj_18_moon`, reversed.
8. Двойка Чайных чашек — `teacups_02`, прямая.
9. Восьмёрка Монет — `coins_08`, прямая.
10. Лорд Чайных чашек — `teacups_lord`, прямой.
11. Лорд Монет — `coins_lord`, прямой clarifier.

| Конфигурация | Время | Calls | Авторский текст | Покрытие | Итог |
|---|---:|---:|---:|---:|---|
| Magnitude Qwen3.5 4B, первый прогон | 153,11 с | 6 | 3 469 знаков после repair | 11/11 | Не прошёл: длина, ложный мотив двух Троек, story flags |
| Magnitude Qwen3.5 4B, после validator patch | 177,91 с | 6 | 3 469 знаков | 11/11 | Не прошёл: длина и мотив Троек остались; validator поймал ошибку |
| Ollama Qwen3.5:9b + Gemma4:12b | 329,88 с | 6 | 4 881 знак | 11/11 | Не прошёл: длина, ложное дублирование 3 и 4, story flags |

Magnitude быстрее примерно в 1,85 раза. В первом draft он пропустил Лорда Монет; repair добавил его. Оба текста превысили 2 500 символов. Magnitude лучше отразил перевёрнутую Тройку Перьев как исцеление/прохождение боли; Ollama слабее отразила это значение.

### Benchmark artifacts
Артефакты лежат вне репозитория в `/tmp/tarot_model_bench/`. Основные:
`qwen3.5_4b_magnitude_final_pipeline.json`,
`qwen3.5_4b_magnitude_final_validator.json`,
`qwen3.5_4b_magnitude_final_numeric_guard.json`,
`ollama_qwen9b_gemma12b_final_validator.json`,
`ollama_qwen9b_gemma12b_final_numeric_guard.json`,
`ollama_gemma12b_qwen9b_final_numeric_guard.json`,
`magnitude_qwen35_4b_tree11_numeric_stress.json`,
`magnitude_qwen35_4b_tree11_numeric_stress_patched.json`,
`ollama_qwen9b_gemma12b_tree11_numeric_stress.json`, Qwen4 7/11-card artifacts.
Temporary adapters: `/tmp/bench_jat_final_pipeline.py`, `/tmp/bench_jat_11card_final.py`. Это не production-код.

## 6. Новые модельные кандидаты, уже установленные

Последний read-only `ollama list` подтвердил наличие. Если не указано иначе, tarot качество не проверялось.

| Модель | Тип/размер в Ollama list | Приоритет |
|---|---|---|
| `qwen3.5:4b` | local, 4,0 GB | Высокий: сравнить с Magnitude Qwen3.5 4B |
| `qwen3.5:9b` | local, 7,6 GB | Уже benchmark baseline |
| `gemma4:e4b` | local, 9,5 GB | Средний, память ограничена |
| `gemma4:12b` | local, 7,7 GB | Уже использовалась как auditor/writer |
| `gpt-oss:20b` | local, 13 GB | Низкий: высокий риск swap на 16 GB |
| `bge-m3:latest` | local embedding, 1,2 GB | Уже использовалась |
| `qwen35-robot:latest` | local, 7,6 GB | Не тестировалась; название не доказывает пригодность |
| `deepseek-v4.1-flash:cloud` | cloud alias | Высокий интерес, только с согласием |
| `glm-5.3-flash:cloud` | cloud alias | Высокий интерес, только с согласием |
| `nemotron-3-super:cloud` | cloud alias | Низкий: языковой список не включает русский |
| `gpt-oss:20b-cloud` | cloud alias | Средний, кандидат для аудита |

Ollama Cloud заявляет zero data retention, но вопрос и расклад всё равно покидают Mac. У GLM-5.3-Flash опубликованы цены $0.15/M input и $0.50/M output; у DeepSeek V4.1 Flash — $0.30/M input и $1.20/M output. Сверять цены и условия перед вызовом.

Внешний кандидат: Qwen 3.8 27B через Groq/Cerebras. Groq показывает JSON Schema mode, instruct/reasoning modes, 131K context, около 450+ tokens/s, $0.80/M input и $4/M output. Cerebras публикует Qwen 3.8 27B, но $5 free trial ограничен по времени, требует payment verification; постоянного free tier нет.

OpenRouter предлагает бесплатные модели, но free variants ограничены; опубликованный лимит — около 50 requests/day и 20 RPM без покупки credits. В старом pipeline 5–6 calls на reading, поэтому это разведка, не надёжная production-основа.

## 7. Что тормозит и ухудшает ответы

**Последовательные calls.** Текущий `interpret_with_ollama` может делать до трёх writer attempts, structured story audit, полную repair generation и повторный audit. На сложных тестах — шесть последовательных calls.

**Большой prompt.** На 11 картах writer видел около 9,3K prompt tokens, repair — 10,5–11,1K. Prefill занимает время. В Magnitude повторные calls иногда имели около 8,9K cached tokens: стабильный префикс уже помогал.

**Противоречия инструкций.** В `system_prompt_ru.md` сказано указывать сцену, анализировать повторы чисел, искать «цепочку Эммы», связывать карты одного романа. В дополнительном prompt из `ollama.py` запрещено добавлять имена персонажей/романы и пересказывать сцены, потому что справочник добавит приложение. `rule_reading_algorithm` и `rule_combos` предлагают думать о взаимодействии героев одного романа, а `story_evidence.py` требует точного подтверждённого факта. Это конфликт данных и инструкций, не недостаток размера модели.

**Факты, которые модель должна считать сама.** Список карт, позиция, orientation, counts мастей/рангов, количество Major и длина известны приложению. Не нужно поручать их свободной генерации.

**Story audit избыточен при правильном разделении.** Если writer не должен упоминать романы/персонажей/сцены, канонический story block может собрать Python. Тогда два сюжетных аудита не нужны для каждого запроса.

**Лимит — hard invariant.** Лимит 2 500 символов модель нарушала на 969 и 2 381 символ. Просьба «пиши короче» не является контролем.

## 8. Список идей улучшения

### P0 — сначала архитектура, без новых моделей

1. **Deterministic facts builder.** До вызова LLM Python строит `ReadingFacts`: карты/позиции/orientation, правильное значение, масти/ранги/counts, повторы с порогами, придворные роли, Major Arcana, роман-группы и evidence. LLM объясняет смысл, не считает факты.
2. **Структурированный JSON output.** Один вызов возвращает `opening`, массив `positions` (ровно N с position_id/card_id/orientation/interpretation), `synthesis`, `advice`, `uncertainties`. Schema динамически строится под draw; проверяется уникальность и точное покрытие позиций. Ollama API поддерживает JSON Schema в `format`. Структура не гарантирует истинность — semantic validation остаётся.
3. **Python renderer.** Приложение само формирует заголовки, названия карт, позиции, справочный блок и подпись. Это гарантирует покрытие и контролируемую длину.
4. **Убрать сюжет из writer prompt.** Не передавать подробный story block, если он не нужен для символического смысла. Сцены/источники рендерить только из проверенной базы.
5. **Устранить prompt/data contradictions.** «Укажи сцену» → «приложение добавит справку»; «герои одного романа взаимодействовали» → «общий роман не доказывает связь»; «анализируй повторяющиеся числа» → «используй только computed facts, threshold 3+»; цепочка Эммы — только если карты реально выпали. Не редактировать авторитетную спецификацию.
6. **Targeted repair.** Исправлять только нарушенное поле: JSON parse, одна пропущенная позиция, одно длинное поле, один numeric claim. Не переписывать весь текст. Один repair; если не прошёл — flag и ручная проверка.
7. **Severity levels.** blocker: пропуск/лишняя карта, неверная позиция/orientation, false numeric count, конкретный unsupported plot fact, hard length. review: неоднозначная трактовка. info: нет curated primary fact, lexical fallback, низкая уверенность retrieval. Отсутствие источника в базе — не автоматическое доказательство ложности.

### P1 — производительность и качество

8. **Компактный context packet.** Для карты передавать ID/name/position/orientation, 2–4 keywords, краткое значение и только нужные поля love/work/advice. Цель для 11 карт — 4–6K prompt tokens вместо 9–11K; проверять на gold set.
9. **Стабильный prompt prefix.** System instructions и schema — неизменяемый префикс; вопрос и карты — после. Magnitude уже показывал около 8,9K cached tokens в повторных вызовах.
10. **Меньше model switching.** Сначала один компактный writer + deterministic checks. Второй LLM только при необходимости. На 16 GB две крупные локальные модели могут вызывать memory pressure и повторную загрузку.
11. **Пересмотреть RAG.** Карты и правила уже выбираются по ID. BGE-M3 нужен для дополнительных combo docs и тематического контекста, а не для повторного поиска известного коду. Измерять precision@k/recall@k. В cache key добавить hash текста документов: текущая проверка IDs + embedding model может пропустить изменение содержимого при прежних IDs и оставить устаревшие embeddings.
12. **Renderer владеет длиной.** Лимиты на каждую позицию, synthesis и advice. Не обрезать по середине предложения; сокращать только конкретное поле.
13. **Два независимых scorecard.** Factual correctness отдельно от качества трактовки (релевантность вопросу, соответствие позиции, глубина, практичность, тон).

### P2 — альтернативные модели и engines

14. **Ollama Qwen3.5:4b vs Magnitude Qwen3.5 4B.** Обе уже установлены. Самый дешёвый следующий локальный A/B. Зафиксировать checkpoint, quantization, template и параметры: квантизации могут отличаться.
15. **Gemma4:e4b.** Уже установлена. Проверить как writer и JSON auditor; размер около 9,5 GB, запускать после остановки остальных моделей и проверки memory pressure.
16. **GPT-OSS 20B local.** Уже установлен, размер около 13 GB. На 16 GB высокий риск swap; не первый приоритет. Только короткий 3-card smoke при свободной памяти.
17. **Ollama Cloud aliases.** При явном согласии и на синтетических вопросах: GLM-5.3-Flash первым; DeepSeek V4.1 Flash вторым; GPT-OSS 20B Cloud как потенциальный auditor; Nemotron 3 Super низкий приоритет из-за языкового покрытия без русского.
18. **Groq/Cerebras Qwen 3.8 27B.** Сильный cloud baseline; проверить JSON Schema, русский, reversed semantics, literary grounding, TTFT и стоимость. API keys и реальные расклады — только с разрешения.
19. **MLX-LM.** Native Apple Silicon engine, prompt caching, KV cache controls, prefill step size и server batching. Может быть быстрее Ollama на M1 Pro. Требует совместимого MLX checkpoint/конвертации; никаких скачиваний без согласия.
20. **llama.cpp server Metal.** GGUF, JSON Schema/grammar decoding, RAM/disk prompt cache и метрики. Проверить chat template. Disk prompt cache экспериментален и хранит prompt data на диске.
21. **Fine-tuning/LoRA — не сейчас.** Четырёх story facts недостаточно. Сначала gold dataset и устранение противоречий. LoRA может помочь стилю/формату, но не заменит source-grounding и детерминированную проверку.

## 9. Предлагаемая архитектура

```
Question + spread + draw
          |
          v
Deterministic facts builder
- card IDs / positions / orientation
- selected upright/reversed meaning
- suit / rank / number counts
- court roles / Major Arcana
- exact story evidence
          |
          v
Compact prompt + dynamic JSON Schema
          |
          v
One writer call
          |
          v
JSON/Pydantic parse
          |
          v
Deterministic validation
- exact position coverage
- ID/orientation match
- numeric claims
- no free plot facts
- per-field / total length
          |
      valid / invalid
          |       |
          |   targeted field repair once
          |       |
          +-------+
              |
              v
Python renderer + canonical source block
              |
              v
Review flags / manual approval
              |
              v
Telegram delivery
```

LLM не меняет список карт; каждый ответ привязан к position ID и card ID; источники рендерятся из базы; полная перепись не является стандартным repair.

## 10. Настоящий benchmark качества

Минимальный gold set: 24–30 сценариев:
- 4 расклада по 3 карты;
- 6 по 5;
- 6 по 7;
- 4 по 10–11;
- 4 стресс-сценария с clarifier, несколькими reversed, разными романами и неоднозначным вопросом.

Включить: только прямые; mixed reversals; карты одного/разных романов; без документированной сцены; несколько courts; только Major; пара одинаковых чисел (не усиленный мотив); три одинаковых числа (усиленный мотив); две разные пары; цепочку Эммы по отдельности/вместе; отрицательное упоминание отсутствующей карты.

Для каждого сценария фиксировать вопрос, positions, cards, orientation, ожидаемое значение, допустимые связи, numeric counts, story facts/sources и запрещённые утверждения.

Оценка 0/1/2: coverage, orientation, значение карты, значение позиции, связность, ответ на вопрос, практический совет, числа, литературная точность, стиль, компактность. Критические ошибки считать отдельно. Human review обязателен на репрезентативной части; LLM judge — дополнительный сигнал.

Метрики: end-to-end, TTFT, prompt tokens/prefill, output tokens/generation, tokens/sec, load duration, cached tokens, calls, repairs, output chars, memory/swap, 429/503, стоимость. Для каждой модели warm/cold и минимум 3 повтора на 3/7/11 картах; сравнивать median и p90.

A/B условия: одинаковый вопрос/cards/positions/orientation, prompt/context, output limits, temperature/top_p/seed, chat template и quantization. Если квантизация отличается, прямо отмечать. Модели на 16 GB запускать последовательно.

## 11. Внешние альтернативы и официальные источники

Проверено 20.12.2026; цены и доступность могут измениться.

1. Ollama Cloud: hosted inference; Ollama заявляет zero data retention, но это облачная обработка. https://ollama.com/blog/cloud-models
2. DeepSeek V4.1 Flash Cloud: context 1M; $0.30/M input и $1.20/M output. https://ollama.com/library/deepseek-v4.1-flash:cloud
3. GLM-5.3-Flash Cloud: context 1M; $0.15/M input и $0.50/M output; hosted US/EU. https://ollama.com/library/glm-5.3-flash:cloud
4. Nemotron 3 Super: 120B total / 12B active; языковой список не включает русский. https://ollama.com/library/nemotron-3-super:cloud
5. Groq Qwen 3.8 27B: JSON Schema, instruct/reasoning, 131K context, около 450+ tps; $0.80/M input, $4/M output. https://console.groq.com/docs/model/qwen/qwen3.8-27b
6. Cerebras Qwen 3.8 27B: $5 trial ограничен и требует payment verification, постоянного free tier нет. https://inference-docs.cerebras.ai/models/choose-a-model и https://inference-docs.cerebras.ai/support/rate-limits
7. OpenRouter free models: около 50 requests/day и 20 RPM для free variants без покупки credits. https://openrouter.ai/collections/free-models и https://openrouter.ai/docs/faq
8. MLX-LM: Apple Silicon, prompt cache, rotating KV cache, prefill controls. https://github.com/ml-explore/mlx-lm
9. llama.cpp server: JSON Schema/grammar, RAM/disk prompt cache, GGUF. https://github.com/ggml-org/llama.cpp/tree/master/tools/server
10. Ollama API: JSON Schema через `format`, `keep_alive`, thinking controls, token/timing metrics. https://docs.ollama.com/api и https://docs.ollama.com/capabilities/thinking
11. Apple MLX: unified memory и локальный Apple Silicon inference. https://machinelearning.apple.com/research/exploring-llms-mlx-m5

## 12. Практический план следующего этапа

**A. Архитектура без новых моделей**
1. Написать pure function `build_reading_facts(payload)`.
2. Ввести Pydantic `ReadingResponse` с фиксированными card/position IDs.
3. Строить JSON Schema динамически под draw.
4. Устранить противоречия prompt/rules в экспериментальной версии.
5. Убрать подробный story prompt из writer input; оставить canonical renderer.
6. Сделать per-field length limits и deterministic renderer.
7. Перевести repair на targeted field repair.
8. Auto-send оставить выключенным.
9. Прогнать все существующие тесты и добавить regression suite.

**B. Локальные уже установленные модели**
1. Ollama `qwen3.5:4b` против Magnitude Qwen3.5 4B.
2. `gemma4:e4b` writer/auditor.
3. Qwen3.5:9b baseline.
4. GPT-OSS 20B только при достаточной свободной памяти.
5. Сравнивать one-writer-call новую архитектуру, а не прежний 6-call pipeline.

**C. Облако — только после согласования**
На синтетических данных: GLM-5.3-Flash Cloud, DeepSeek V4.1 Flash Cloud, GPT-OSS 20B Cloud, Groq Qwen 3.8 27B, Cerebras Qwen 3.8 27B. Проверить стоимость, rate limits, TTFT, schema compliance, data handling и стабильность.

**D. Engine A/B**
MLX-LM на M1 Pro; llama.cpp Metal; Ollama остаётся baseline.

**E. Gold benchmark**
24–30 сценариев, 2–3 модели, единая рубрика и human review. Не выбирать модель по одному удачному раскладу или общему leaderboard.

## 13. Критерии production readiness

- 100% покрытие позиций на gold set.
- 0 критических ошибок карт и ориентаций.
- 0 ложных numeric claims.
- 0 неподтверждённых конкретных литературных фактов.
- 0 hard length violations.
- Измеренный repair success rate.
- Human-reviewed качество смысла.
- p50/p90 latency для 3/7/11 карт.
- Измерены cold start и memory pressure.
- Проверены cloud costs/privacy, если cloud.
- Ручная проверка доступна.
- Auto-send — только отдельным решением после стабильного периода.

Предварительные цели, не результаты: 3–7 карт — 30–45 секунд; 10–11 карт — 60–90 секунд local либо 20–30 секунд cloud. Если это не достигается, UI честно показывает ожидание и не выдаёт непроверенный текст.

## 14. Проверки и текущее состояние

Последний полный прогон экспериментальной версии:
- Ruff passed.
- Ruff format check passed (30 файлов).
- mypy Success (19 source files).
- pytest: 48 passed.
- E2E smoke: passed.
- Mini App ESLint: passed.
- Vite production build: passed.
- `git diff --check`: passed.
- В экспериментальной копии не обнаружены `.env`, `.sqlite`, `.sqlite3`, `.db`.
- Auto-send off; commit/push не выполнялись.

Новый read-only осмотр Ollama list показал Qwen3.5:4b, Qwen3.5:9b, Gemma4:e4b, Gemma4:12b, GPT-OSS 20B, BGE-M3 и cloud aliases DeepSeek V4.1 Flash, GLM-5.3 Flash, Nemotron 3 Super, GPT-OSS 20B. При подготовке этого документа модели не скачивались и не запускались.

## 15. Итог

Не нужно прямо сейчас запускать ещё один большой benchmark старого pipeline: он сравнит модели в архитектуре, которая сама порождает лишние вызовы, длинный контекст и противоречивые требования.

Сначала deterministic facts builder + structured response + Python renderer + targeted repair. Затем локальный A/B на уже установленных Qwen3.5:4b, Magnitude Qwen3.5 4B и Gemma4:e4b. Если локального качества недостаточно — cloud aliases на синтетических данных и только после согласования.

**Модель должна интерпретировать; приложение должно гарантировать факты, структуру, арифметику, источники, длину и безопасность.**

