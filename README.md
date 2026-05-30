# Семантичний пошук за науковими статтями arXiv

Навчальний проєкт (GoIT NoSQL, Завдання 2): end-to-end пайплайн семантичного пошуку
по анотаціях наукових статей arXiv — від сирого JSONL-дампу до гібридного пошуку
(BM25 + щільні вектори, об'єднані через Reciprocal Rank Fusion).

Пайплайн будує ембеддинги анотацій моделлю `allenai/specter2_base` (спеціалізованою на
наукових текстах), завантажує їх у векторну БД **Pinecone** (serverless), а далі демонструє:
чистий семантичний пошук із фільтрами за метаданими, порівняння метрик подібності
(cosine / dot / L2), дві стратегії чанкування довгих анотацій і гібридний пошук
із ранговим злиттям.

> Запити та приклади наводяться англійською (як у тексті завдання), пояснення — українською.

### Стратифікована вибірка 10 000 статей

Сирий дамп arXiv (3 050 852 рядки) **впорядкований за arXiv id**, тобто найстаріші статті йдуть
першими. Якби ми просто взяли «перші 10 000 рядків», то отримали б майже виключно фізику 2007 року —
без cs.LG / cs.CL / cs.CV і без статей після 2015-го, тож демо-фільтри й семантичні запити були б
порожніми чи беззмістовними. Тому `01_prepare_data.py` робить **стратифіковану reservoir-вибірку**
(seed=42) з усього корпусу: ~6000 статей категорій `cs.*`/`stat.ML` + ~4000 інших. Результат —
збалансований зріз із роками 1992–2026 і живими топ-категоріями (cs.CV 1133, cs.LG 999, cs.CL 657,
cs.AI 314, cs.RO 304), де фільтр A (`cs.LG` ∧ `year ≥ 2021`) дає 740 статей, а фільтр B (`year < 2015`) —
2209 статей. Саме це робить усі демонстрації нижче змістовними.

---

## Структура репозиторію

```
.
├── .env                       # PINECONE_API_KEY (створює користувач; у .gitignore)
├── .env.example               # шаблон без секрету
├── .gitignore                 # ігнорує дані, ембеддинги, секрети, сирий дамп
├── requirements.txt           # пін-версії залежностей (Python 3.12, NumPy < 2)
├── SPEC.md                    # внутрішній контракт команди (імена, шляхи, схеми)
├── arxiv-metadata-oai-snapshot.json   # сирий дамп arXiv (~4.9 ГБ, JSONL; у .gitignore)
├── data/
│   └── arxiv_subset.parquet   # підмножина 10 000 статей (генерує крок 01)
├── embeddings/
│   └── embeddings.npy         # матриця ембеддингів (N, 768) float32 (крок 02)
├── scripts/
│   ├── 01_prepare_data.py     # JSONL → очищена підмножина → parquet
│   ├── 02_embed.py            # SPECTER2 (CLS pooling) → нормалізовані вектори → .npy
│   ├── 03_load_to_pinecone.py # створення індексу arxiv-papers + батч-upsert
│   ├── 04_search.py           # семантичний пошук, фільтри, порівняння метрик
│   ├── 05_chunking.py         # fixed/semantic чанкування + два chunk-індекси
│   └── 06_hybrid_search.py    # BM25 + вектори + RRF (k=60)
└── README.md                  # цей файл
```

## Як запустити

1. **Середовище** (Python 3.12, бо torch/sentence-transformers мають надійні колеса під 3.12; NumPy тримаємо `< 2`):

   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   ```

2. **Секрети.** Скопіюйте `.env.example` у `.env` і впишіть свій ключ Pinecone (free Starter tier):

   ```dotenv
   PINECONE_API_KEY=your-api-key-here
   PYTORCH_ENABLE_MPS_FALLBACK=1
   ```

   Ключ зчитується через `os.environ["PINECONE_API_KEY"]` і **ніде не хардкодиться**.

3. **Дані.** Покладіть `arxiv-metadata-oai-snapshot.json` у корінь проєкту (сирий JSONL-дамп arXiv).

4. **Порядок запуску** (усі скрипти стартують **з кореня проєкту**):

   ```bash
   .venv/bin/python scripts/01_prepare_data.py     # → data/arxiv_subset.parquet
   .venv/bin/python scripts/02_embed.py            # → embeddings/embeddings.npy
   .venv/bin/python scripts/03_load_to_pinecone.py # → індекс arxiv-papers у Pinecone
   .venv/bin/python scripts/04_search.py           # семантичний пошук + метрики
   .venv/bin/python scripts/05_chunking.py         # chunk-індекси + пошук по чанках
   .venv/bin/python scripts/06_hybrid_search.py    # гібридний пошук + RRF
   ```

   Залежності кроків: `02 ← 01`; `03 ← 01 + 02`; `04/05/06 ← 03` (живий індекс) + `.env` із ключем.

---

# Частина 1. Вибір інструментів і модель ембеддингів

## 1.2.1. Векторна БД: Pinecone vs Qdrant vs Chroma

Для зберігання та пошуку щільних векторів існує три популярні (й архітектурно дуже різні) варіанти.

| Критерій | **Pinecone** | **Qdrant** | **Chroma** |
|---|---|---|---|
| Модель розгортання | Повністю керована (managed) хмара; serverless-архітектура (з 2024) | Open-source; self-host **або** керована хмара (Qdrant Cloud), гібрид, private | Open-source; embedded/локальна за замовчуванням, є клієнт-серверний і хмарний режими |
| Ліцензія | Пропрієтарна (тільки як сервіс) | Apache-2.0 | Apache-2.0 |
| Мова ядра | Закрите (як сервіс) | Rust | Rust (ядро з 1.0) + Python-обгортка |
| Контроль над даними | Дані живуть у хмарі вендора | Повний (можна тримати в себе) | Повний (можна тримати в себе, навіть просто в процесі застосунку) |
| Масштаб / продуктивність | Прозоре горизонтальне масштабування «під ключ», стабільні затримки у проді | Низькі затримки й висока пропускна здатність (Rust), сильна фільтрація за payload | Оптимізований під швидке прототипування та локальний RAG; із 1.0 з'явились реплікація, S3-сховище, hybrid search |
| Експлуатація | Не треба нічого адмініструвати | Треба адмініструвати (або платити за Cloud) | Майже нульове налаштування для старту |

**Коли який обирати.**
- **Pinecone** — коли потрібен «turnkey»-сервіс у проді без власної інфраструктури: масштаб, доступність і затримки забезпечує вендор, а команда зосереджується на застосунку. Платою за це є vendor lock-in і пропрієтарність.
- **Qdrant** — коли важливі повний контроль над даними, складна фільтрація за метаданими та найкращі затримки/throughput на власному залізі, але є готовність адмініструвати кластер (або взяти Qdrant Cloud).
- **Chroma** — коли потрібно швидко прототипувати, робити локальний RAG чи дослідницький експеримент: embedded-режим піднімається в кілька рядків, без окремого сервера.

У цьому проєкті обрано **Pinecone**, бо завдання навчальне й вимагає роботи саме з керованою векторною БД: достатньо отримати API-ключ і працювати з індексом, не розгортаючи й не адмініструючи власний сервіс. Free Starter tier повністю покриває обсяг у 10 000 векторів та три індекси.

Джерела: [Pinecone pricing](https://www.pinecone.io/pricing/), [Qdrant (Apache-2.0)](https://github.com/qdrant/qdrant), [Chroma (Apache-2.0)](https://github.com/chroma-core/chroma), [Vector DB comparison 2025](https://sysdebug.com/posts/vector-database-comparison-guide-2025/).

## 1.2.2. Чому `allenai/specter2_base`, а не `all-MiniLM-L6-v2`

Ключова відмінність — **доменна спеціалізація** та формат вхідних даних.

`all-MiniLM-L6-v2` — це **загальнопризначена** sentence-transformers модель (384-вимірні вектори),
донавчена на **понад 1 млрд** пар речень загального вебу контрастивним об'єктивом; призначення —
універсальні задачі: семантичний пошук, кластеризація, similarity речень
([картка моделі](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)). Вона «знає трохи про все»,
але не налаштована саме на наукову лексику й на структуру «заголовок + анотація».

`allenai/specter2_base` — це **доменна модель для наукових документів** (768-вимірні вектори),
побудована на `bert-base-uncased`, донавчена від `SciBERT` і **навчена на понад 6 млн триплетів
цитувань** наукових статей. У картці прямо сказано, що модель приймає на вхід
*"the combination of title and abstract of a scientific paper or a short textual query"*
([картка `allenai/specter2`](https://huggingface.co/allenai/specter2)) — тобто саме той формат,
який ми кодуємо: `f"{title} [SEP] {abstract}"`.

Для нашої задачі (пошук споріднених статей за анотацією) безпосередньо релевантний **proximity-адаптер**
`allenai/specter2`, про який картка каже:
> *"This is a retrieval specific adapter. For tasks where given a paper query, other relevant papers have to be retrieved from a corpus, use this adapter to generate the embeddings."*
> *"Encode papers as queries and candidates eg. Link Prediction, Nearest Neighbor Search"*
> ([allenai/specter2](https://huggingface.co/allenai/specter2))

Отже SPECTER2 навчений саме на **семантичній близькості наукових статей через цитування**: статті, що
цитують одна одну, опиняються поруч у векторному просторі. Для корпусу arXiv це дає набагато
осмисленіші сусідства, ніж загальна MiniLM. Додаткові переваги: вища вимірність (768 проти 384) краще
розділяє близькі наукові теми, а навчання від SciBERT означає кращу обізнаність із науковою термінологією.

> Технічна заувага (з `SPEC.md`): SPECTER2 навчений із **CLS pooling**, а `SentenceTransformer("allenai/specter2_base")`
> мовчки бере MEAN pooling. Тому модель будуємо явно з `models.Pooling(..., pooling_mode_cls_token=True)`,
> інакше якість тихо просідає. Це підтверджує і код у картці моделі: ембеддинг беруть як
> `output.last_hidden_state[:, 0, :]` — тобто перший (`[CLS]`) токен.

Джерела: [allenai/specter2_base](https://huggingface.co/allenai/specter2_base), [allenai/specter2](https://huggingface.co/allenai/specter2), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

## 1.2.3. Що картка моделі каже про метрику подібності (і чому метрика важлива)

**Факт (перевірено по картках `allenai/specter2_base` і `allenai/specter2`): рекомендованої метрики
подібності картка НЕ задає.** У документації немає згадки ані про cosine, ані про dot product, ані про
euclidean — описано лише архітектуру, задачі, адаптери та спосіб отримання ембеддингів (CLS-токен).
Тому жодної цитати «використовуйте таку-то метрику» навести не можна — її просто немає.

Що з цього випливає на практиці. За відсутності прямої вказівки слід спиратися на **конвенцію та спосіб
навчання моделі**. SPECTER2 навчений контрастивним лоссом на триплетах цитувань — тобто модель
оптимізували так, щоб **кутова** близькість (а не абсолютна довжина) векторів відповідала
семантичній спорідненості. Стандартна конвенція для таких моделей — **косинусна подібність**: вона
порівнює лише напрямок векторів, ігноруючи їхню довжину.

**Чому метрика індексу має збігатися з тим, як модель навчали.** Якщо модель оптимізована під кутову
(косинусну) близькість, то й індекс має ранжувати за тією самою геометрією. Інакше «найближчі» за
метрикою індексу вектори можуть не збігатися з «найсхожішими» за задумом моделі — ранжування
спотворюється. Тому в проєкті ми (а) **нормалізуємо** ембеддинги при кодуванні (`normalize_embeddings=True`)
і (б) створюємо індекс Pinecone з `metric="cosine"`. Для одиничних (нормалізованих) векторів cosine, dot
і L2 дають **той самий порядок** результатів (доведення нижче), тож вибір узгоджений із навчанням і стійкий.

## 1.3. Доведення: cosine ≡ dot product для нормалізованих векторів

Косинусна подібність двох векторів `a` та `b` визначається як

```
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)
```

де `a · b = Σ aᵢ·bᵢ` — скалярний (dot) добуток, а `‖a‖ = √(a · a)` — евклідова норма.

Якщо вектори **нормалізовані до одиничної довжини**, тобто `‖a‖ = ‖b‖ = 1`, то знаменник дорівнює `1 · 1 = 1`, і формула спрощується до

```
cos(a, b) = (a · b) / (1 · 1) = a · b
```

Отже для одиничних векторів **косинусна подібність тотожно дорівнює скалярному добутку**. Саме тому, коли ми кодуємо з `normalize_embeddings=True`, ранжування за cosine і за dot product збігається до останнього знака — це не наближення, а математична тотожність. (Емпіричне підтвердження — у виводі `04_search.py`, частина 3.)

---

# Частина 3. Порівняння метрик подібності

> Відповіді нижче **підтверджено фактичним прогоном** `04_search.py` (повний вивід — у секції «Виводи скриптів»).

## 3.1. Чи збігаються топ-5 за cosine та за dot product? Чому?

**Так, збігаються — і це не випадковість, а наслідок нормалізації.** Як показано в 1.3, для одиничних
векторів `cos(a,b) = a · b`. Оскільки всі наші ембеддинги нормалізовані (`normalize_embeddings=True`),
для будь-якого запиту значення cosine і dot для кожного документа **рівні**, а отже й відсортований
список (топ-5) ідентичний. Розбіжність могла б виникнути лише за ненормалізованих векторів (див. 3.3).

**Підтверджено прогоном:** для запиту `"teaching machines to recognize objects in pictures"` скрипт
друкує `cosine == dot (топ-5 збігається)? True` — топ-5 за обома метриками ідентичний документ-у-документ
(ті самі скори 0.9108 / 0.9093 / 0.9072 / 0.9046 / 0.9031, той самий порядок).

## 3.2. Чи відрізняється топ-5 за L2 (евклідовою відстанню)? Чому?

**Ранжування за L2 збігається з cosine/dot (з точністю до напрямку сортування), бо вектори
нормалізовані.** Для одиничних векторів справедливо `‖a − b‖² = 2 − 2·(a·b)` (повне виведення — у 6.3).
Тобто квадрат L2-відстані — це **монотонно спадна** функція скалярного добутку: чим більший `a·b`
(вища подібність), тим менша відстань. Монотонне перетворення **не змінює порядок** елементів, тож топ-5
за зростанням L2 = топ-5 за спаданням cosine. Єдина відмінність — напрямок сортування (для cosine/dot
шукаємо максимум, для L2 — мінімум).

**Підтверджено прогоном:** скрипт друкує `L2 == cosine (топ-5 збігається)? True` — ті самі п'ять статей
у тому самому порядку, лише з відстанями за зростанням (0.4224 < 0.4258 < 0.4309 < 0.4367 < 0.4403),
тоді як cosine/dot — за спаданням подібності.

## 3.3. Що було б, якби ембеддинги НЕ були нормалізовані?

Тоді три метрики могли б давати **різні** топ-5.
- **Cosine** усе одно враховує лише напрямок (ділить на норми), тож лишався б стабільним.
- **Dot product** почав би «винагороджувати» довгі вектори: документ із великою нормою отримав би
  високий скор навіть за помірної кутової близькості — тобто dot перестав би збігатися з cosine.
- **L2** змішує і напрямок, і різницю довжин, тому теж розійшлася б із cosine.

Саме тому нормалізація — не косметика, а умова, за якої вибір метрики перестає впливати на ранжування
й узгоджується з тим, як навчали SPECTER2 (кутова близькість).

---

# Частина 4. Чанкування довгих анотацій (теорія)

Скрипт `05_chunking.py` бере 30 статей із найдовшими анотаціями та чанкує їх двома способами:
**fixed** (вікно ~100 слів, overlap 20 слів) і **semantic** (склеювання речень до ~150 слів).

## 4.1. Яка стратегія дає осмисленіші чанки?

**Семантична (за реченнями) — як правило, осмисленіша.** Вона ріже текст по природних межах думки
(речення/абзаци), тому кожен чанк лишається самодостатнім фрагментом зі збереженим контекстом; ембеддинг
такого чанка чистіше відображає одну ідею. **Fixed**-стратегія ріже за лічильником слів, не зважаючи на
зміст: одна думка може розірватися між двома чанками, а в один чанк потрапити «хвіст» однієї думки й
«початок» іншої. Натомість fixed простіша, передбачувана за розміром і добре працює на однорідному
тексті без вираженої структури речень. Для наукових анотацій (чіткі речення) семантичний підхід зазвичай
виграє за релевантністю.

**З прогону `05_chunking.py`** (30 статей із найдовшими анотаціями, 299–486 слів): для запиту
`"graph neural networks for molecules"` обидві стратегії на першому місці дають той самий цільовий чанк#0
статті «Weisfeiler-Lehman goes Dynamic… Graph Neural Networks», але **semantic** дає трохи вищий і
«чистіший» скор (0.9089 проти 0.9053 у fixed) і піднімає в топ змістовно зв'язані chunk#0/#1 тієї самої
статті, тоді як fixed розпорошує по чанках #0/#2/#3 із розірваними реченнями. Тобто semantic-чанки
осмисленіші саме тому, що межі чанків збігаються з межами думок.

## 4.2. Чи є розрізані речення і як це впливає на ембеддинги?

**При fixed-чанкуванні розрізані речення майже неминучі**: межа вікна (≈100 слів) рідко припадає рівно
на крапку, тож речення часто обривається посеред думки, а наступний чанк починається з його продовження.
Для ембеддингів це шкідливо: модель кодує **граматично та семантично неповний** фрагмент, вектор стає
«розмитим» і гірше відповідає будь-якому осмисленому запиту; обидва уламки речення дають слабші,
менш точні вектори. Overlap (20 слів) частково лікує це, бо межова фраза дублюється в сусідньому чанку,
але не усуває проблему повністю. Семантична стратегія за побудовою ріже по `.?!`, тож речення лишаються
цілими і ця вада не виникає.

## 4.3. Як overlap впливає на кількість чанків і покриття?

**Overlap збільшує кількість чанків і покращує покриття контексту на межах.** Для тексту з `W` слів,
вікна `w` і кроку `w − o` (де `o` — overlap) кількість чанків приблизно `⌈(W − o) / (w − o)⌉` — тобто
чим більший overlap, тим менший ефективний крок і тим **більше** чанків (більше векторів, більше місця
в індексі, дорожчий пошук). Натомість overlap **підвищує покриття**: думка, що падає на стик вікон, тепер
повністю присутня принаймні в одному чанку, тож релевантний фрагмент не «провалюється» між чанками й має
шанс знайтися. Це класичний компроміс «надлишковість vs повнота»: 20 слів overlap при вікні 100 (20%) —
помірний баланс.

**Підтверджено числами прогону:** ті самі 30 статей дали **128 fixed-чанків** проти **92 semantic-чанків**.
Fixed дає на ~39% більше чанків саме через 20-слівний overlap (вікно 100 слів, ефективний крок 80) — кожні
80 слів породжують новий вектор, і межові фрази дублюються між сусідніми чанками. Semantic ріже по реченнях
до ~150 слів без overlap, тому чанків менше, вони довші й самодостатні. Більше чанків (fixed) = більше місця
в індексі й щільніше покриття меж; менше чанків (semantic) = дешевший індекс і цілісніші фрагменти.

---

# Частина 5. Гібридний пошук і RRF (теорія)

Скрипт `06_hybrid_search.py` поєднує **BM25** (лексичний пошук, `rank_bm25.BM25Okapi` по `title + abstract`)
і **щільні вектори** (Pinecone, SPECTER2), зливаючи їх через **Reciprocal Rank Fusion**.

## 5.1. Який метод кращий і коли?

Загальне правило:
- **BM25 (лексичний)** виграє на запитах із точними термінами, абревіатурами, назвами методів та іменами,
  які буквально присутні в тексті (напр. `"BERT fine-tuning"`): він шукає збіг слів, тож точний токен
  знаходить надійно, але «не розуміє» синонімів і перефразувань.
- **Семантичний (вектори)** виграє на перефразуваннях і концептуальних запитах, де потрібних слів у тексті
  може й не бути (напр. `"making computers understand human emotions from text"` → sentiment analysis):
  він порівнює зміст, а не букви, але може «промахуватися» на рідкісних точних термінах.
- **Гібрид (RRF)** зазвичай найстабільніший у середньому по різнотипних запитах: бере сильні сторони обох
  і згладжує провали кожного окремо.

**Переможці по кожному з трьох демо-запитів (з прогону `06_hybrid_search.py`):**

- **`"BERT fine-tuning"` (точний термін) → виграв BM25.** BM25-топ1 = «A BERT-based Hierarchical
  Classification Model…» (cs.CL); усі топ-BM25 буквально містять «BERT». Vector-топ1 = «StratFormer:
  Adaptive Opponent Modeling…» (cs.AI) — семантика «поплила» на трансформери/RL і пропустила буквальний
  токен BERT. Hybrid-топ1 — той самий BERT-документ, тобто гібрид зберіг сильнішого (лексичного) лідера.
- **`"Yann LeCun convolutional networks"` (ім'я + тема) → виграв BM25/hybrid за тематичними токенами.**
  BM25-топ1 = «A Fully Convolutional Neural Network for Speech Enhancement» (cs.LG) — ловить токени
  `convolutional`/`networks`. Vector-топ1 = «Scalable Forward-Forward Algorithm» (cs.LG). Hybrid-топ1 —
  той самий BM25-документ. Чесне застереження: **у вибірці немає статей власне Yann LeCun**, тож BM25
  ранжує не за іменем (його просто немає в корпусі), а за тематичними токенами — цей запит показує межу
  лексичного пошуку, коли шуканої сутності в даних нема.
- **`"making computers understand human emotions from text"` (перефраз) → виграла семантика.**
  Vector-топ1 = «Improving Language Models for Emotion Analysis…» (cs.CL) — точно по темі. BM25-топ1 =
  «Understanding Emotional Hijacking in Metaverse» (cs.HC) — лексичний збіг слова «emotional», але не
  зовсім по темі. Hybrid-топ1 = «Combining psychoanalysis and computer science… emotions…» (cs.CL) —
  гібрид підняв на 1-ше місце консенсусний документ (див. 5.2).

## 5.2. Чому в гібридному топ-5 з'являються документи, відсутні в окремих топ-5?

Бо RRF **винагороджує консенсус**. Документ, що в жодному з методів не потрапив у топ-1, але стабільно
посідає, скажімо, 3–6 місця **в обох** списках, накопичує суму обернених рангів від обох методів і може
обігнати документ, який «вистрілив» першим місцем лише в одному методі, а в іншому взагалі відсутній.
Тобто гібридний топ-5 — це не перетин і не об'єднання двох топ-5, а **переранжування** ширшого пулу
кандидатів (ми беремо `TOP_K_FUSION = 10` від кожного методу): документ із позицій 6–10 одного методу,
підкріплений присутністю в іншому, цілком може піднятися в фінальний топ-5.

**Наочний приклад із прогону** (запит про емоції): документ «Combining psychoanalysis and computer
science…» **не був №1 у жодному окремому методі** (≈4-е місце в BM25, ≈5-е у vector), але став **№1 у
hybrid** із `RRF = 0.03101`. Другим іде «Multi-Task Learning… Emotion-Cause Extraction» з `RRF = 0.03016`
(теж присутній в обох списках). Зверни увагу на масштаб: ці два документи мають RRF ≈ 0.030, що **вдвічі
більше** за 0.0164 — а 0.0164 = `1/(60+1)` — рівно стільки набирає документ, який стоїть №1 лише в **одному**
списку й відсутній у другому. Це кількісно показує суть RRF: присутність у **обох** ранкінгах (хай і не на
першому місці) б'є одиничну перемогу в одному.

## 5.3. Вплив константи k у RRF (k=60 vs k=1)

**Reciprocal Rank Fusion** (Cormack, Clarke, Büttcher, SIGIR 2009) ранжує документ за сумою обернених рангів
по всіх методах:

```
score(d) = Σ_методи 1 / (k + rank_d)
```

де `rank_d` — позиція документа в списку методу (рахуємо **з 1**), а `k` — згладжувальна константа.
У роботі автори емпірично підібрали **k = 60** на даних TREC і показали, що це значення добре
узагальнюється на різні колекції ([Cormack et al. 2009, PDF](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf);
[пояснення формули](https://bigdataboutique.com/blog/reciprocal-rank-fusion-how-it-works-and-when-to-use-it)).

Роль `k` — наскільки «крута» вага рангу:
- **k = 1** дуже **загострює** різницю між топовими позиціями: внесок 1-го місця `1/(1+1)=0.5`, 2-го —
  `1/(1+2)≈0.333`, тобто перше місце домінує, а нижні ранги майже не важать. RRF фактично «слухає» лише
  лідерів кожного методу й чутливіша до викидів (outlier-систем).
- **k = 60** **згладжує** криву: внесок 1-го місця `1/61≈0.0164`, 2-го — `1/62≈0.0161` — різниця між
  сусідніми рангами крихітна, тож ваги спадають полого. Це **знижує вплив випадкових «перших місць»** від
  одного методу й піднімає документи, які стабільно присутні в кількох списках (консенсус важливіший за
  одиничну перемогу). Саме тому k=60 — галузевий стандарт за замовчуванням.

Коротко: малий `k` → пріоритет лідерам і вищий ризик впливу викидів; великий `k` (60) → пріоритет
консенсусу й стабільніше злиття.

---

# Частина 6. Підсумкові аналітичні запитання

## 6.1. Семантичний пошук vs BM25: приклади та загальне правило

Із роботи пайплайна (3 демо-запити):
- `"BERT fine-tuning"` — **точний термін**: тут зазвичай сильніший **BM25**, бо слова `BERT` і
  `fine-tuning` буквально є в текстах статей.
- `"Yann LeCun convolutional networks"` — **ім'я автора + тема**: BM25 ловить рядок `LeCun`, семантика —
  тематику CNN; гібрид часто найкращий.
- `"making computers understand human emotions from text"` — **перефраз**: тут виграє **семантичний**
  пошук, бо в анотаціях про sentiment/emotion analysis цих конкретних слів може не бути.

**Що реально показав прогін** (точні топ-5 — у секції «Виводи скриптів», зведення — у таблиці 3×3):
- **BM25 переміг** на `"BERT fine-tuning"` (топ-1 містить буквальний токен «BERT») і на
  `"Yann LeCun convolutional networks"` (топ-1 за токенами `convolutional`/`networks`) — обидва запити
  складаються з точних термінів, що буквально присутні в текстах.
- **Семантика перемогла** на `"making computers understand human emotions from text"`: vector-топ1 —
  стаття cs.CL про emotion analysis, у якій немає буквальних слів запиту («making», «computers»,
  «understand»), тоді як BM25 вивів менш релевантну статтю лише за словом «emotional».

Це рівно ілюструє правило нижче.

**Загальне правило:** обирай **BM25** для точних термінів, кодів, абревіатур, імен та рідкісних токенів
(збіг слів); обирай **семантику** для перефразувань, синонімів і концептуальних запитів (збіг змісту); для
надійності на змішаному потоці запитів — **гібрид** (RRF), який поєднує обидва сигнали.

## 6.2. Вплив розміру чанка

- **Занадто малі чанки (10–15 слів):** фрагмент майже не несе контексту, ембеддинг «шумний» і
  неспецифічний; багато майже однакових векторів, роздутий індекс, погана точність — фрагмент може збігтися
  з запитом випадково, без реальної релевантності статті.
- **Занадто великі чанки (500+ слів):** в один вектор «упаковано» кілька різних думок, вектор стає
  усередненим і «розмитим»; специфічний запит погано матчиться, бо релевантна деталь розчиняється серед
  стороннього тексту (втрата precision). Плюс ризик упертися в `max_seq_length=512` токенів моделі —
  «хвіст» чанка просто обріжеться й не закодується.
- **Оптимум:** для наукових анотацій — приблизно **100–150 слів** (як у наших fixed≈100 і semantic≈150):
  достатньо контексту для осмисленого вектора, але одна-дві суміжні думки, а не весь документ. Це й
  пояснює вибір параметрів у `05_chunking.py`.

## 6.3. Невідповідна метрика: euclidean-індекс на нормалізованих векторах (виведення L2 ↔ cosine)

Питання: що буде, якщо створити індекс із **неправильною** метрикою — наприклад `metric="euclidean"` —
для **нормалізованих** векторів? Відповідь дає просте виведення.

Нехай `a` та `b` — одиничні вектори (`‖a‖ = ‖b‖ = 1`). Розкриємо квадрат евклідової (L2) відстані через
скалярний добуток:

```
‖a − b‖² = (a − b) · (a − b)
         = a·a − 2·(a·b) + b·b
         = ‖a‖² + ‖b‖² − 2·(a·b)
         = 1 + 1 − 2·(a·b)
         = 2 − 2·(a·b)
```

А оскільки для одиничних векторів `a·b = cos θ` (див. 1.3), маємо:

```
‖a − b‖² = 2 − 2·cos θ
```

Звідси видно, що **квадрат L2-відстані — це монотонно спадна функція косинусної подібності**: коли
`cos θ` зростає (вектори схожіші), `‖a − b‖²` спадає, і навпаки. Монотонне перетворення **зберігає порядок**,
тому ранжування «найближчі за L2» **тотожне** ранжуванню «найсхожіші за cosine» — лише з протилежним
напрямком сортування (мінімум L2 ↔ максимум cosine).

**Висновок:** для **нормалізованих** векторів euclidean-індекс дасть **той самий топ-K**, що й cosine —
помилки в результатах не буде. Небезпека з'являється лише за **ненормалізованих** векторів: тоді
`‖a−b‖² = ‖a‖² + ‖b‖² − 2·(a·b)` залежить ще й від довжин, формула `2 − 2·cosθ` не діє, і euclidean почне
давати інше (часто гірше) ранжування, ніж задумано під час навчання моделі. Тому правило просте:
**нормалізувати вектори і брати метрику, узгоджену з навчанням** (для SPECTER2 — cosine).

## 6.4. Обмеження Pinecone Starter і масштабування до 10 млн статей

**Обмеження free Starter tier (станом на 2026), з якими стикається проєкт:**
- до **5 індексів** на проект (тож усі наші три — `arxiv-papers`, `arxiv-chunks-fixed`,
  `arxiv-chunks-semantic` — співіснують вільно; це більше, ніж 1 індекс зі старого тексту завдання);
- **2 ГБ** сховища;
- регіон **тільки `aws us-east-1`**;
- місячні квоти **2M Write Units** і **1M Read Units**;
- 1 проект, до 2 користувачів.

Для нашої підмножини (10 000 × 768-вимірних векторів + обрізані метадані) цих лімітів достатньо.

**Що фактично показав прогін.** Під час пайплайна на free tier було створено **три індекси одночасно** —
`arxiv-papers` (10 000 векторів), `arxiv-chunks-fixed` (128 векторів) і `arxiv-chunks-semantic`
(92 вектори) — **без жодної помилки квот**. Це емпірично спростовує стару тезу завдання про «лише 1 індекс»:
сучасний Starter дозволяє до 5. `index.describe_index_stats()` для основного індексу показав
`total_vector_count = 10000` і `index_fullness = 0.0` — тобто 10k векторів займають мізерну частку 2 ГБ,
і жодного обмеження read/write units на цьому обсязі ми не зустріли.

**Як масштабувати до 10 млн статей:**
- **Перейти з free на платний serverless/pod-based** план — зняти ліміт 2 ГБ та квоти RU/WU; serverless
  масштабує сховище й трафік прозоро, pod-based дає прогнозовану ємність/латентність.
- **Namespaces** — логічно ділити дані (за роком, категорією arXiv тощо) в межах індексу; запити йдуть в
  один namespace, що зменшує простір пошуку й латентність.
- **Sharding** — розкладати вектори по кількох шардах/індексах для горизонтального масштабу запису й читання.
- **Зберігати повний текст зовні** — у Pinecone тримати лише вектор + мінімальні метадані для фільтрів,
  а повні анотації/PDF — у зовнішньому сховищі (S3/об'єктне сховище чи звичайна БД) і підтягувати за `id`
  після пошуку. Це обходить ліміт метаданих (40 КБ/вектор) і економить дороге векторне сховище.
- **Обрати регіон/інфраструктуру під навантаження** і за потреби стиснути вектори (квантизація) задля
  економії пам'яті на масштабі 10⁷.

Джерела: [Pinecone database limits](https://docs.pinecone.io/reference/api/database-limits),
[Pinecone quotas and limits](https://docs.pinecone.io/reference/quotas-and-limits),
[Pinecone free plan](https://www.pinecone.io/blog/serverless-free/).

---

# Виводи скриптів

> Нижче — **реальні** термінальні виводи кожного кроку (прогрес-бари прибрано, текст дослівний).

### `01_prepare_data.py` — підготовка даних

Завантажено 10 000 статей стратифікованою вибіркою з 3 050 852 рядків; топ-категорії, роки 1992–2026,
перевірка демо-фільтрів; з'явився `data/arxiv_subset.parquet`.

```text
Оброблено рядків дампу: 3,050,852
Прийнятних CS/ML-статей у потоці: 788,186 → у вибірці: 6,000
Прийнятних інших статей у потоці: 2,262,666 → у вибірці: 4,000
Завантажено статей (разом): 10000
Топ-10 категорій:
category
cs.CV       1133
cs.LG        999
cs.CL        657
cs.AI        314
cs.RO        304
cs.IT        283
cs.CR        260
quant-ph     260
hep-ph       239
hep-th       202
Name: count, dtype: int64
Розподіл за роками (5-річні бакети):
year
1990      44
1995     189
2000     352
2005     533
2010    1091
2015    2073
2020    3863
2025    1855
Name: count, dtype: int64
Перевірка придатності для демо-фільтрів:
  cs.LG усього: 999
  cs.LG та year>=2021 (фільтр A): 740
  year<2015 (фільтр B): 2209
  роки: min=1992, max=2026
Приклад запису:
{'id': '1210.1505', 'title': 'A Comparative Study of SIP Overload Control Algorithms', 'abstract': 'Recent collapses of SIP servers in the carrier networks indicates two potential problems of SIP: (1) the current SIP design does not easily scale up to large network sizes, and (2) the built-in SIP overload control mechanism cannot handle overload conditions effectively. In order to help carriers prevent widespread SIP network failure effectively, this chapter presents a systematic investigation of current state-of-the-art overload control algorithms. To achieve this goal, this chapter first reviews two basic mechanisms of SIP, and summarizes numerous experiment results reported in the literatures which demonstrate the impact of overload on SIP networks. After surveying the approaches for modeling the dynamic behaviour of SIP networks experiencing overload, the chapter presents a comparison and assessment of different types of SIP overload control solutions. Finally it outlines some research opportunities for managing SIP overload control.', 'authors': 'Hong Y., Huang C., Yan J.', 'year': 2012, 'category': 'cs.NI'}
Збережено в data/arxiv_subset.parquet
```

### `02_embed.py` — побудова ембеддингів (SPECTER2, CLS pooling)

Закодовано 10 000 текстів, розмірність 768, норма першого вектора = 1.0000 (підтверджує нормалізацію);
з'явився `embeddings/embeddings.npy` форми `(10000, 768)`.

```text
Текстів для кодування: 10000
Закодовано текстів: 10000
Розмірність ембеддингу: 768
Норма першого ембеддингу: 1.0000
Збережено в embeddings/embeddings.npy
```

### `03_load_to_pinecone.py` — завантаження в індекс `arxiv-papers`

Індекс створено (dim=768, cosine, aws/us-east-1), 10 000 векторів завантажено батчами по 200;
`total_vector_count = 10000`, `index_fullness = 0.0`.

```text
Створюю індекс 'arxiv-papers' (dim=768, metric=cosine, aws/us-east-1)...
Індекс 'arxiv-papers' створено й готовий.
Завантажено: 10000 рядків parquet, ембеддинги (10000, 768)
Завантажую 10000 векторів у 'arxiv-papers' батчами по 200...
index.describe_index_stats():
{'dimension': 768,
 'index_fullness': 0.0,
 'namespaces': {'': {'vector_count': 10000}},
 'total_vector_count': 10000}
Total vector count: 10000
```

### `04_search.py` — семантичний пошук, фільтри, порівняння метрик

Релевантний семантичний топ-5; фільтр A (`reinforcement learning`, `year ≥ 2021`, `cs.LG`) і фільтр B
(`year < 2015`) повертають різні набори; локальне порівняння метрик: `cosine == dot? True`,
`L2 == cosine? True`.

```text
Індекс: arxiv-papers | статей у parquet: 10000
======================================================================
1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК
======================================================================
Запит: "teaching machines to recognize objects in pictures"
  #1  score=0.9095  [cs.RO, 2022.0]
      TAILOR: Teaching with Active and Incremental Learning for Object   Registration
      When deploying a robot to a new task, one often has to train it to detect novel objects, which is time-consuming and labor-intensive. We present TAILOR -- a method and system for object registration w...
  #2  score=0.9083  [cs.CL, 2026.0]
      TechING: Towards Real World Technical Image Understanding via VLMs
      Professionals working in technical domain typically hand-draw (on whiteboard, paper, etc.) technical diagrams (e.g., flowcharts, block diagrams, etc.) during discussions; however, if they want to edit...
  #3  score=0.9076  [cs.CL, 2016.0]
      Teaching natural language to computers
      "Natural Language," whether spoken and attended to by humans, or processed and generated by computers, requires networked structures that reflect creative processes in semantic, syntactic, phonetic, l...
  #4  score=0.9037  [cs.HC, 2024.0]
      How explainable AI affects human performance: A systematic review of the   behavioural consequences of saliency maps
      Saliency maps can explain how deep neural networks classify images. But are they actually useful for humans? The present systematic review of 68 user studies found that while saliency maps can enhance...
  #5  score=0.9036  [cs.RO, 2019.0]
      LeRoP: A Learning-Based Modular Robot Photography Framework
      We introduce a novel framework for automatic capturing of human portraits. The framework allows the robot to follow a person to the desired location using a Person Re-identification model. When compos...
======================================================================
2. ПОШУК З ФІЛЬТРАЦІЄЮ (за метаданими)
======================================================================
--- Приклад A: reinforcement learning, останні 5 років AND category=cs.LG ---
Запит: "reinforcement learning"   filter={'year': {'$gte': 2021}, 'category': {'$eq': 'cs.LG'}}
  #1  score=0.9566  [cs.LG, 2023.0]
      Diverse Policies Converge in Reward-free Markov Decision Processe
      Reinforcement learning has achieved great success in many decision-making tasks, and traditional reinforcement learning algorithms are mainly designed for obtaining a single optimal solution. However,...
  #2  score=0.9558  [cs.LG, 2023.0]
      Minimax-Bayes Reinforcement Learning
      While the Bayesian decision-theoretic framework offers an elegant solution to the problem of decision making under uncertainty, one question is how to appropriately select the prior distribution. One ...
  #3  score=0.9548  [cs.LG, 2024.0]
      Decision Mamba: Reinforcement Learning via Sequence Modeling with   Selective State Spaces
      Decision Transformer, a promising approach that applies Transformer architectures to reinforcement learning, relies on causal self-attention to model sequences of states, actions, and rewards. While t...
  #4  score=0.9522  [cs.LG, 2025.0]
      Gym4ReaL: A Suite for Benchmarking Real-World Reinforcement Learning
      In recent years, \emph{Reinforcement Learning} (RL) has made remarkable progress, achieving superhuman performance in a wide range of simulated environments. As research moves toward deploying RL in r...
  #5  score=0.9506  [cs.LG, 2023.0]
      Mimicking To Dominate: Imitation Learning Strategies for Success in   Multiagent Competitive Games
      Training agents in multi-agent competitive games presents significant challenges due to their intricate nature. These challenges are exacerbated by dynamics influenced not only by the environment but ...
--- Приклад B: старіші статті (year < 2015), будь-яка категорія ---
Запит: "reinforcement learning"   filter={'year': {'$lt': 2015}}
  #1  score=0.9430  [cs.AI, 2012.0]
      Near-Optimal BRL using Optimistic Local Transitions
      Model-based Bayesian Reinforcement Learning (BRL) allows a found formalization of the problem of acting optimally while facing an unknown environment, i.e., avoiding the exploration-exploitation dilem...
  #2  score=0.9383  [cs.AI, 2004.0]
      Applying Policy Iteration for Training Recurrent Neural Networks
      Recurrent neural networks are often used for learning time-series data. Based on a few assumptions we model this learning task as a minimization problem of a nonlinear least-squares cost function. The...
  #3  score=0.9302  [cs.LG, 2013.0]
      Approximate Kalman Filter Q-Learning for Continuous State-Space MDPs
      We seek to learn an effective policy for a Markov Decision Process (MDP) with continuous states via Q-Learning. Given a set of basis functions over state action pairs we search for a corresponding set...
  #4  score=0.9228  [cs.CE, 2014.0]
      Reinforcement Learning Based Algorithm for the Maximization of EV   Charging Station Revenue
      This paper presents an online reinforcement learning based application which increases the revenue of one particular electric vehicles (EV) station, connected to a renewable source of energy. Moreover...
  #5  score=0.9204  [cs.AI, 2013.0]
      My Brain is Full: When More Memory Helps
      We consider the problem of finding good finite-horizon policies for POMDPs under the expected reward metric. The policies considered are {em free finite-memory policies with limited memory}; a policy ...
--- Порівняння A vs B ---
  A: усі результати з category=cs.LG (категорії: ['cs.LG']), роки [2023.0, 2024.0, 2025.0] (всі >= 2021).
  B: фільтр лише за роком (< 2015), категорії будь-які; роки [2004.0, 2012.0, 2013.0, 2014.0].
  Висновок: фільтрація за метаданими звужує видачу ще ДО ранжування за схожістю —
  той самий запит дає зовсім різні набори статей залежно від рамок року/категорії.
======================================================================
3. ПОРІВНЯННЯ МЕТРИК (локально, на embeddings.npy)
======================================================================
Завантажено локальних ембеддингів: shape=(10000, 768)
Запит: "teaching machines to recognize objects in pictures"
--- Cosine similarity (топ-5) ---
  #1  0.9108  TAILOR: Teaching with Active and Incremental Learning for Object   Registration
  #2  0.9093  TechING: Towards Real World Technical Image Understanding via VLMs
  #3  0.9072  Teaching natural language to computers
  #4  0.9046  How explainable AI affects human performance: A systematic review of the   behavioural consequences of saliency maps
  #5  0.9031  LeRoP: A Learning-Based Modular Robot Photography Framework
--- Dot product (топ-5) ---
  #1  0.9108  TAILOR: Teaching with Active and Incremental Learning for Object   Registration
  #2  0.9093  TechING: Towards Real World Technical Image Understanding via VLMs
  #3  0.9072  Teaching natural language to computers
  #4  0.9046  How explainable AI affects human performance: A systematic review of the   behavioural consequences of saliency maps
  #5  0.9031  LeRoP: A Learning-Based Modular Robot Photography Framework
--- L2 distance (топ-5) ---
  #1  0.4224  TAILOR: Teaching with Active and Incremental Learning for Object   Registration
  #2  0.4258  TechING: Towards Real World Technical Image Understanding via VLMs
  #3  0.4309  Teaching natural language to computers
  #4  0.4367  How explainable AI affects human performance: A systematic review of the   behavioural consequences of saliency maps
  #5  0.4403  LeRoP: A Learning-Based Modular Robot Photography Framework
--- Нотатка ---
  cosine == dot (топ-5 збігається)? True
  L2 == cosine (топ-5 збігається)?  True
  Пояснення: вектори нормалізовані (||v||=1), тому dot(a,q)=cos(a,q) — топ-5 ідентичні.
  Для одиничних векторів ||a-q||^2 = 2 - 2*cos(a,q), отже L2 — монотонно спадна функція
  від cosine → ранжування L2 (за зростанням відстані) теж збігається з cosine.
Готово.
```

### `05_chunking.py` — чанкування + chunk-індекси

30 статей (299–486 слів) → fixed 128 чанків, semantic 92 чанки; створено `arxiv-chunks-fixed` і
`arxiv-chunks-semantic`; пошук по чанках повертає осмислені фрагменти (назва статті + фрагмент чанка).

```text
Обрано 30 статей із найдовшими анотаціями (299–486 слів).
FIXED chunking:    128 чанків
SEMANTIC chunking: 92 чанків
Створюю індекс 'arxiv-chunks-fixed'...
Індекс 'arxiv-chunks-fixed' готовий.
Створюю індекс 'arxiv-chunks-semantic'...
Індекс 'arxiv-chunks-semantic' готовий.
Статистика індексів:
  arxiv-chunks-fixed:    128 векторів
  arxiv-chunks-semantic: 92 векторів
======================================================================
ЗАПИТ: graph neural networks for molecules
======================================================================
--- FIXED (top-5) ---
  score=0.9053 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#0: Graph Neural Networks (GNNs) are a large class of relational models for graph processing. Recent theoretical studies on the expressive power of GNNs have focused on two issues. On the one hand, it has
  score=0.8910 | Hybridization Number on Three Rooted Binary Trees is EPT
     chunk#0: Phylogenetic networks are leaf-labelled directed acyclic graphs that are used to describe non-treelike evolutionary histories and are thus a generalization of phylogenetic trees. The hybridization num
  score=0.8851 | Hybridization Number on Three Rooted Binary Trees is EPT
     chunk#3: reconstruct a network without having to guess the underlying topology. Our techniques generalize to more than three input trees with the exception of one key lemma that maps nodes in the network to tr
  score=0.8790 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#3: nodes and edges. This paper considers generic GNN models and appropriate 1-WL tests for those domains. Then, the known results on the expressive power of GNNs are extended to the mentioned domains: it
  score=0.8785 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#2: the expressive capability of GNNs in this domain is essential for practical reasons and, in addition, it requires a new analyzing approach due to the difference in the architecture of dynamic GNNs com
--- SEMANTIC (top-5) ---
  score=0.9089 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#0: Graph Neural Networks (GNNs) are a large class of relational models for graph processing. Recent theoretical studies on the expressive power of GNNs have focused on two issues. On the one hand, it has
  score=0.8962 | Hybridization Number on Three Rooted Binary Trees is EPT
     chunk#0: Phylogenetic networks are leaf-labelled directed acyclic graphs that are used to describe non-treelike evolutionary histories and are thus a generalization of phylogenetic trees. The hybridization num
  score=0.8861 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#1: Dynamic graphs are widely used in modern applications; hence, the study of the expressive capability of GNNs in this domain is essential for practical reasons and, in addition, it requires a new analy
  score=0.8789 | Query Complexity of Tournament Solutions
     chunk#0: A directed graph where there is exactly one edge between every pair of vertices is called a {\em tournament}. Finding the "best" set of vertices of a tournament is a well studied problem in social cho
  score=0.8662 | Hybridization Number on Three Rooted Binary Trees is EPT
     chunk#1: The algorithm for two trees uses the close connection to acyclic agreement forests to achieve a linear exponent in the running time, while previous algorithms for more than two trees (explicitly or im
======================================================================
ЗАПИТ: transformer attention mechanism
======================================================================
--- FIXED (top-5) ---
  score=0.8867 | Atherosclerotic carotid plaques on panoramic imaging: an automatic   detection using deep learning with small dataset
     chunk#2: on a small database of 65 panoramic images. Due to a small amount of available training data, we had to use data augmentation by changing the brightness and randomly flipping and rotating cropped regi
  score=0.8806 | Atherosclerotic carotid plaques on panoramic imaging: an automatic   detection using deep learning with small dataset
     chunk#3: 0.5. Our novelty lies in that we have showed the efficiency of the Faster R-CNN algorithm in detecting ACPs on routine panoramic images based on a small database. There is a need to further improve th
  score=0.8602 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#3: nodes and edges. This paper considers generic GNN models and appropriate 1-WL tests for those domains. Then, the known results on the expressive power of GNNs are extended to the mentioned domains: it
  score=0.8570 | Atherosclerotic carotid plaques on panoramic imaging: an automatic   detection using deep learning with small dataset
     chunk#1: as a source of available data for computerized methods of automatic detection in order to significantly increase timely diagnosis of ACPs. Recently, there has been a definite breakthrough in the field
  score=0.8563 | Optimal To-Do List Gamification for Long Term Planning
     chunk#3: Web and app services. We assessed the scalability of our method by applying it to to-do lists with increasingly larger numbers of goals, sub-goals per goal, hierarchically nested levels of subgoals. W
--- SEMANTIC (top-5) ---
  score=0.8859 | Atherosclerotic carotid plaques on panoramic imaging: an automatic   detection using deep learning with small dataset
     chunk#1: In this study we used the Faster Region-based Convolutional Network (Faster R-CNN) for deep learning. We aimed to assess the operation of the algorithm on a small database of 65 panoramic images. Due 
  score=0.8701 | Optimal To-Do List Gamification for Long Term Planning
     chunk#2: We found that the method provided through our API is able to tackle fairly large to-do lists having a 576 tasks. This indicates that our method is suitable for real-world applications.
  score=0.8614 | Hybridization Number on Three Rooted Binary Trees is EPT
     chunk#2: The main open problem therefore is to establish a similar mapping for more than three trees.
  score=0.8589 | Escape of the martian protoatmosphere and initial water inventory
     chunk#2: If this was not the case... (continued)
  score=0.8580 | Weisfeiler-Lehman goes Dynamic: An Analysis of the Expressive Power of   Graph Neural Networks for Attributed and Dynamic Graphs
     chunk#2: Then, the known results on the expressive power of GNNs are extended to the mentioned domains: it is proven that GNNs have the same capability as the 1-WL test, the 1-WL equivalence equals unfolding e
```

### `06_hybrid_search.py` — гібридний пошук + RRF

Для 3 запитів — топ-5 BM25 / топ-5 vector / топ-5 hybrid (з RRF-скором); видно, як гібрид піднімає
консенсусні документи (особливо запит про емоції: RRF=0.03101 за присутність в обох списках).

```text
================================================================================
ЧАСТИНА 5 — Гібридний пошук (BM25 + вектори) через RRF
================================================================================
Завантаження моделі SPECTER2 (CLS pooling)...
Статей у корпусі: 10000
Побудова локального BM25-індексу (title + abstract)...
BM25-індекс готовий: 10000 документів.
================================================================================
ЗАПИТ (точний термін): "BERT fine-tuning"
================================================================================
  --- ТОП-5 BM25 ---
  1. A BERT-based Hierarchical Classification Model with Applications in Chinese Commodity Classification  |  cs.CL  |  2025
  2. Natural Language Understanding with Privacy-Preserving BERT  |  cs.CL  |  2021
  3. Review Conversational Reading Comprehension  |  cs.CL  |  2019
  4. Automatic Proficiency Assessment in L2 English Learners  |  cs.CL  |  2025
  5. Benchmarking Image Embeddings for E-Commerce: Evaluating Off-the Shelf   Foundation Models, Fine-Tuning Strategies and Practical Trade-offs  |  cs.CV  |  2025
  --- ТОП-5 VECTOR ---
  1. StratFormer: Adaptive Opponent Modeling and Exploitation in Imperfect-Information Games  |  cs.AI  |  2026
  2. Warm-Start AlphaZero Self-Play Search Enhancements  |  cs.AI  |  2020
  3. Tight Guarantees for Interactive Decision Making with the   Decision-Estimation Coefficient  |  cs.LG  |  2023
  4. Procedural generation of meta-reinforcement learning tasks  |  cs.LG  |  2023
  5. Dual-Gated Epistemic Time-Dilation: Autonomous Compute Modulation in Asynchronous MARL  |  cs.MA  |  2026
  --- ТОП-5 HYBRID (RRF) ---
  1. [RRF=0.01639] A BERT-based Hierarchical Classification Model with Applications in Chinese Commodity Classification  |  cs.CL  |  2025
  2. [RRF=0.01639] StratFormer: Adaptive Opponent Modeling and Exploitation in Imperfect-Information Games  |  cs.AI  |  2026
  3. [RRF=0.01613] Natural Language Understanding with Privacy-Preserving BERT  |  cs.CL  |  2021
  4. [RRF=0.01613] Warm-Start AlphaZero Self-Play Search Enhancements  |  cs.AI  |  2020
  5. [RRF=0.01587] Review Conversational Reading Comprehension  |  cs.CL  |  2019
================================================================================
ЗАПИТ (ім'я автора): "Yann LeCun convolutional networks"
================================================================================
  --- ТОП-5 BM25 ---
  1. A Fully Convolutional Neural Network for Speech Enhancement  |  cs.LG  |  2016
  2. Towards Dropout Training for Convolutional Neural Networks  |  cs.LG  |  2015
  3. Ultimate tensorization: compressing convolutional and FC layers alike  |  cs.LG  |  2016
  4. Asymptotic generalization error of a single-layer graph convolutional   network  |  cs.LG  |  2024
  5. Convolutional Neural Networks on Randomized Data  |  cs.CV  |  2019
  --- ТОП-5 VECTOR ---
  1. Scalable Forward-Forward Algorithm  |  cs.LG  |  2025
  2. Venturing into Uncharted Waters: The Navigation Compass from Transformer   to Mamba  |  cs.CL  |  2024
  3. SpikeZIP-TF: Conversion is All You Need for Transformer-based SNN  |  cs.NE  |  2024
  4. A Simple Dynamic Learning Rate Tuning Algorithm For Automated Training   of DNNs  |  cs.LG  |  2019
  5. Generating Neural Networks with Neural Networks  |  stat.ML  |  2018
  --- ТОП-5 HYBRID (RRF) ---
  1. [RRF=0.01639] A Fully Convolutional Neural Network for Speech Enhancement  |  cs.LG  |  2016
  2. [RRF=0.01639] Scalable Forward-Forward Algorithm  |  cs.LG  |  2025
  3. [RRF=0.01613] Towards Dropout Training for Convolutional Neural Networks  |  cs.LG  |  2015
  4. [RRF=0.01613] Venturing into Uncharted Waters: The Navigation Compass from Transformer   to Mamba  |  cs.CL  |  2024
  5. [RRF=0.01587] Ultimate tensorization: compressing convolutional and FC layers alike  |  cs.LG  |  2016
================================================================================
ЗАПИТ (перефраз): "making computers understand human emotions from text"
================================================================================
  --- ТОП-5 BM25 ---
  1. Understanding Emotional Hijacking in Metaverse  |  cs.HC  |  2024
  2. AImoclips: A Benchmark for Evaluating Emotion Conveyance in Text-to-Music Generation  |  cs.SD  |  2025
  3. The emotions that we perceive in music: the influence of language and   lyrics comprehension on agreement  |  cs.SD  |  2019
  4. Combining psychoanalysis and computer science: an empirical study of the   relationship between emotions and the Lacanian discourses  |  cs.CL  |  2024
  5. Emojinize: Enriching Any Text with Emoji Translations  |  cs.CL  |  2024
  --- ТОП-5 VECTOR ---
  1. Improving Language Models for Emotion Analysis: Insights from Cognitive   Science  |  cs.CL  |  2024
  2. Optimize_Prime@DravidianLangTech-ACL2022: Emotion Analysis in Tamil  |  cs.CL  |  2022
  3. Multi-Task Learning and Adapted Knowledge Models for Emotion-Cause   Extraction  |  cs.CL  |  2021
  4. Expansion Quantization Network: An Efficient Micro-emotion Annotation and Detection Framework  |  cs.CL  |  2024
  5. Combining psychoanalysis and computer science: an empirical study of the   relationship between emotions and the Lacanian discourses  |  cs.CL  |  2024
  --- ТОП-5 HYBRID (RRF) ---
  1. [RRF=0.03101] Combining psychoanalysis and computer science: an empirical study of the   relationship between emotions and the Lacanian discourses  |  cs.CL  |  2024
  2. [RRF=0.03016] Multi-Task Learning and Adapted Knowledge Models for Emotion-Cause   Extraction  |  cs.CL  |  2021
  3. [RRF=0.01639] Understanding Emotional Hijacking in Metaverse  |  cs.HC  |  2024
  4. [RRF=0.01639] Improving Language Models for Emotion Analysis: Insights from Cognitive   Science  |  cs.CL  |  2024
  5. [RRF=0.01613] AImoclips: A Benchmark for Evaluating Emotion Conveyance in Text-to-Music Generation  |  cs.SD  |  2025
================================================================================
Готово. RRF k=60, по 10 кандидатів від кожного методу, фінально топ-5.
================================================================================
```

---

# Порівняльна таблиця методів (Частина 5): 3 запити × 3 методи

Топ-1 кожного методу з фактичного прогону `06_hybrid_search.py` (RRF k=60, по 10 кандидатів від методу).

| Запит | BM25 (топ-1) | Vector / SPECTER2 (топ-1) | Hybrid / RRF (топ-1) | Хто кращий і чому |
|---|---|---|---|---|
| `"BERT fine-tuning"` (точний термін) | A BERT-based Hierarchical Classification Model… (cs.CL) | StratFormer: Adaptive Opponent Modeling… (cs.AI) | A BERT-based Hierarchical Classification Model… (cs.CL) | **BM25** — точний токен «BERT» буквально в тексті; семантика «поплила» на трансформери/RL, гібрид зберіг BM25-лідера |
| `"Yann LeCun convolutional networks"` (ім'я автора) | A Fully Convolutional Neural Network for Speech Enhancement (cs.LG) | Scalable Forward-Forward Algorithm (cs.LG) | A Fully Convolutional Neural Network for Speech Enhancement (cs.LG) | **BM25/hybrid** — ранжує за токенами `convolutional`/`networks`; статей самого LeCun у вибірці немає, тож ім'я не спрацьовує |
| `"making computers understand human emotions from text"` (перефраз) | Understanding Emotional Hijacking in Metaverse (cs.HC) | Improving Language Models for Emotion Analysis… (cs.CL) | Combining psychoanalysis and computer science… emotions… (cs.CL) | **Семантика/hybrid** — концепт без точних слів запиту; RRF підняв №1 консенсусний документ (≈4 у BM25, ≈5 у vector), RRF=0.03101 |

---

# Примітка про `.gitignore`

Секрети та важкі/згенеровані артефакти **не комітяться** — вони перелічені у `.gitignore`:
- `.env` (містить `PINECONE_API_KEY`) — секрети ніколи не потрапляють у git;
- `data/` та `*.parquet` — згенерована підмножина даних;
- `embeddings/` та `*.npy` — матриця ембеддингів;
- `arxiv-metadata-oai-snapshot.json` — сирий дамп arXiv (~4.9 ГБ).

Для відтворення середовища у репозиторії лишаються лише код (`scripts/`), `requirements.txt`,
`.env.example` (шаблон без ключа), `SPEC.md` і цей `README.md`.
