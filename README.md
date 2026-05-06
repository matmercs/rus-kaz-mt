# Машинный перевод RU → KZ

Решение соревнования по машинному переводу с русского на казахский. Финальный результат: **0.727** на публичном лидерборде (среднее BLEU и chrF++).

## Архитектура

**Базовая модель:** [`deepvk/kazRush-ru-kk`](https://huggingface.co/deepvk/kazRush-ru-kk) — encoder–decoder T5, ~197M параметров, специализирован на паре ru→kk (предобучен на ~12M пар). Делается полный fine-tune всех весов.

Почему не NLLB: на той же задаче NLLB-1.3B + LoRA (см. `v4_kaggle.ipynb`) выбивает ~0.65, а маленький доменный T5 — ~0.72 при меньшем compute. Узкая модель с маленьким vocab (8K vs 256K у NLLB) сходится быстрее и не упирается в OOM на логитах.

## Пайплайн

```
train.csv ──► [очистка + валидация] ──► [fine-tune kazRush] ──► [MBR-инференс] ──► submission.csv
                                                  │
test.csv ─────────────────────────────────────────┘
```

### 1. Очистка данных

- NFC-нормализация, удаление zero-width символов, схлопывание пробелов
- исправление латинских гомоглифов в кириллическом контексте
- удаление точных дубликатов пар `(russian, translation)`
- фильтрация по отношению длин `target/source ∈ [0.25, 3.0]`, доле кириллицы в source `≥ 0.3`, ограничению длины `≤ 1500` символов

### 2. Валидация

- из train выкидываются строки, source которых встречается в test
- стратифицированная выборка 3000 строк по квантильным бакетам длины (`random_state=42`)
- метрики: sacrebleu BLEU + chrF++, агрегат — среднее

### 3. Обучение (`final/rus-kaz-v7-train.ipynb`)

| параметр | значение |
|---|---|
| max length | 256 |
| per device batch | 8 |
| grad accumulation | 8 (effective batch 64) |
| epochs | 3 |
| learning rate | 5e-5 |
| scheduler | cosine, warmup 3% |
| optimizer | AdamW, weight decay 0.01 |
| precision | fp16 + gradient checkpointing |
| best model | по min eval loss |

На T4 одна эпоха ≈ 3ч.

### 4. Инференс с MBR (`final/rus-kaz-v7-infer-mbr.ipynb`)

Beam search оптимизирует likelihood, а не chrF++. **Minimum Bayes Risk** буквально оптимизирует целевую метрику:

1. для каждой исходной фразы генерируется N=10 кандидатов через сэмплирование (`top_p=0.92`, `temperature=0.75`)
2. выбирается кандидат с максимальным средним sentence chrF++ к остальным кандидатам
3. постобработка: повторная нормализация, замена пустых на `.`, gold substitution по точному совпадению source из train

Замена beam→MBR дала +1 пункт на LB (0.717 → 0.727).

## Структура репозитория

```
.
├── README.md
├── baseline_notebook.ipynb     # 0-baseline: NLLB-200-distilled-1.3B без обучения + LoRA
├── v4_kaggle.ipynb             # промежуточный: NLLB-1.3B + LoRA, ~0.65 LB
├── final/
│   ├── rus-kaz-v7-train.ipynb  # обучение kazRush
│   └── rus-kaz-v7-infer-mbr.ipynb  # инференс c MBR
└── submission_v7.csv           # финальный сабмит (0.727 LB)
```

## Воспроизведение

1. положить `train.csv` и `test.csv` в `machine-translation-part-1/` (или подключить как датасет в Kaggle с тем же именем)
2. запустить `final/rus-kaz-v7-train.ipynb` — на выходе чекпоинт в `v7-best/`
3. в `final/rus-kaz-v7-infer-mbr.ipynb` указать `MODEL_DIR` на полученный чекпоинт и запустить — получится `submission.csv`

## Что пробовалось и не зашло

- NLLB-1.3B + LoRA (`v4_kaggle.ipynb`) — ~0.65, потолок из-за обобщённой модели
- второй раунд дообучения v7 ещё на 3 эпохи с LR=2e-5 — улучшение в пределах шума, переобучение близко
- multi-seed ансамбль из 3 моделей с разным R-Drop α + объединённый MBR-пул — не дал заметного прироста при втрое большем compute, оставлен v7 как финал
