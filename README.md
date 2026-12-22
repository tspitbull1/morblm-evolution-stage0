# MorbLM — Модифікація мовної моделі та модульний Runtime v1.0

> **Прикладна еволюція `10.35M` мовної моделі `MorbLM` на основі досліджень [`CGE Studio`](https://github.com/tspitbull1/CGE-Studio)** — портативні геометричні органи (`GOR`), програмування у просторі ваг (`iWSP`), крос-модельне `Socket`-перенесення, 32-байтний латентний протокол та `MorbLM Runtime v1.0` (`0%` модифікації базових ваг у Runtime).

![Runtime](https://img.shields.io/badge/runtime-MorbLM%20v1.0-purple)
![Version](https://img.shields.io/badge/version-v1.29.2-blue)
![Backbone](https://img.shields.io/badge/backbone-10.35M%20FP32%20%7C%200%25%20modified-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Manifest](https://img.shields.io/badge/manifest-Ed25519--signed-success)

---

## Розділення проєктів

Два напрями фізично розділені на два самодостатні репозиторії без дублювання коду:

| Репозиторій | Роль | Що міститься |
| :--- | :--- | :--- |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** *(цей репозиторій)* | **Модифікація мовної моделі `MorbLM` та модульний Runtime v1.0** | `Stage 0–5` (паспорт, базовий контроль і негативний контроль Full SFT), `Stage 12` (`GOR`), `Stage 13` (`iWSP`), `FGL-01`–`FGL-10` для `MorbLM`, `Stage 14–18` (компілятор органів, Socket-перенесення, гібридна семантична верифікація, 32B латентний протокол, Whisper ASR), `morblm_unified_cli.py`, `MorbLMCompanionAdapter`, Ed25519-маніфест і препринти. |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** | **Дослідницька лабораторія** | Фундаментальні дослідження геометрії представлень (`GEO-01`–`GEO-11c`), пам'яті, що зберігає докази (`MEM-01`–`MEM-11c`), `ASG-01`–`ASG-05`, `ATG-180`, `JET`, `PSR-01`, пререєстрований `FGL-00`–`FGL-06` та NiceGUI інспектор аудиту. |

---

## Паспорт замороженого бекбону

| Параметр | Значення |
| :--- | :--- |
| **Активний бекбон** | `MorbLM_v0.4b_sft` (`0%` змін базових ваг під час роботи Runtime) |
| **Незмінний контроль** | `GuppyLM_baseline.pt` (read-only контроль для всіх порівнянь) |
| **Архітектура** | `custom_gpt`, 6 шарів, `d_model=384`, 6 голів, FFN `768`, LayerNorm, learned `pos_emb` |
| **Параметри** | `8,775,168` унікальних / `10,348,032` зі зв'язаними `tok_emb`/`lm_head` (`FP32`) |
| **Контекст / Словник** | `max_seq_len=256`, BPE `3,866` токенів у матриці `4,096` |
| **Бандл Runtime** | `MorbLM_v1_0_bundle.pt` (`+694.41 KB` / `+2.02%`, Ed25519 + SHA-256 перевірено) |

---

## Чому модульні органи, а не Full SFT?

Повне донавчання (`MorbLM_v0.5`) на арифметиці та структурованих задачах викликало **катастрофічне забування**: точність на базовому `stage2_v1` впала зі **`100% → 10%`**, а арифметика досягла лише **`13.0%`**.

**MorbLM Runtime v1.0** лишає базові ваги **на 100% замороженими** й маршрутизує структуровані запити до верифікованих мікро-органів:
- **Interpretable Weight-Space Programming (`iWSP`):** `32` точні аналітичні параметри (`IWS-01` рівність, `IWS-02` max/delta, `IWS-03` add/sub) + `IWS-08` солвер `MEM-10` — **`100.0%`** на In-Dist та `10× OOD`.
- **Portable Geometric Organs (`GOR`) та SAE-компілятор:** 10-нейронні органи, витягнуті із `L5` SAE донора й перенесені між архітектурами (`GuppyLM → MorbLM → Qwen2.5-0.5B`) через неконтрольований лінійний `Socket`.
- **Гібридна семантична верифікація (Stage 17.3):** `IWS-01` числовий контроль + zero-leakage `AdversarialPairAdapter` (`23,153` параметрів) — **`87.50%`** (`100%` на всіх 5 українських категоріях).
- **Однопрохідний 32-байтний латентний протокол (Stage 16.6 / 17.6):** `8-float` повідомлення (`40 B` із 2 прапорцями) — **`94.44% ± 1.92%`** (`+12.22 pp` над контролем Random 32B) і **`1.55×`** швидше за 2-прохідну схему.

---

## Бенчмарки MorbLM Runtime v1.0 (CPU-only, `v1.29.2`)

| Бенчмарк / Етап | Вибірка | Точність | Затримка Runtime | Примітка |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 16.2 Арифметика (парний)** | `N = 20` | **`100.0%`** vs `0%` gen | `0.093 ms` (mean) | **`588.6×`** швидше за 8-tok генерацію (`54.74 ms`) |
| **Stage 16.2 `MEM-10` (парний)** | `N = 20` | **`100.0%`** vs `0%` gen | `0.750 ms` (mean) | **`130.2×`** швидше за 12-tok генерацію (`97.65 ms`) |
| **Stage 17.2 Arith `10× OOD`** | `N = 300` (3 seeds) | **`100.0%`** | **`0.0234 ms`** (`p99`) | Lazy cold-start: `1.05 ms` |
| **Stage 17.2 `MEM-10` Blind** | `N = 456` (3 seeds) | **`100.0%`** | **`0.3727 ms`** (`p99`) | Full+SHA256: `121.8 ms`; Peak RSS: `324.5 MB` |
| **Stage 17.4 Поширення помилок** | `N = 100` | **`100.0%`** валідних | `0.0%` тихих помилок | 3 класи ін'єкції збоїв |
| **Stage 17.9 Open-Ended Reg.** | `N = 300` | `FP=0%`, `FN=0%` | `100%` парний збіг | Raw `v0.4b` проти Runtime |
| **Stage 18.3 Whisper ASR** | `N = 16` | **`100.0%`** | — | Numeric, semantic та no-hijack тести |

### Огляд еволюції (`Stage 0` → `Stage 18`)

- **Stage 0–5:** Паспорт моделі, фабрики датасетів, SFT `MorbLM v0.4b` (`94.53%` `stage2_v1`) і негативний контроль Full SFT `v0.5`.
- **Stage 12 (`GOR-01`–`07`):** CKA (`L5 = 0.64`), Socket-only контроль (`0.57` vs `0.00`), INT8 стиснення (`3.97×`), gated router (`0.000 → 0.900`).
- **Stage 13 (`iWSP`):** Аналітичні мікро-органи, Text Bottleneck (`100%` SHA-256 match), уніфікований контролер (`100% / 100% / 98.33%`), `MEM-10` гібрид (`100.0%`).
- **FGL (`fgl01`–`fgl10`):** Feature atlas, causal steering, abstention circuit і blind-валідація для пайплайну `MorbLM`.
- **Stage 14–15b:** Аудит відтворюваності, узагальнення `iWSP`, автономний компілятор органів, перенесення на `Qwen2.5-0.5B`, contrastive view adapter.
- **Stage 16–18:** Runtime цілісність та Ed25519-маніфест, парні бенчмарки, 32B латентний протокол, гібридна семантична перевірка, 300-запитова регресія, shared latent space Procrustes та Whisper ASR.

> Повна таблиця всіх етапів: **[`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md)**.

---

## Структура репозиторію

```text
morblm-evolution-stage0/
├── morblm_unified_cli.py    # Канонічний CLI для MorbLM Runtime v1.0
├── integrations/            # Адаптер MorbLMCompanionAdapter (Tier-0)
├── models/guppy/loader.py   # Легкий завантажувач бекбону та GuppyLM
├── artifacts_manifest.json  # Ed25519-підписаний SHA-256 маніфест (.sig + .pub)
├── audit/                   # Паспорти архітектури, weight diffs, інвентаризація
├── data/ datasets/          # Маніфести датасетів (важкі файли у CGE_DATA_DIR)
├── docs/                    # Препринти (PDF/LaTeX/MD), release notes, план Stage 14–15
├── reports/                 # Звіти Stage 0–18, MorbLM FGL01–10, бенчмарки (+2 базові MEM-звіти)
├── scripts/                 # 63 скрипти навчання, органів, експорту ONNX, CLI і check_morblm.sh
├── tests/                   # Тести консистентності, Ed25519-маніфесту, приватності та iWSP/CLI
├── MORBLM_EVOLUTION.md      # Повний журнал еволюції Stage 0–18
├── pyproject.toml           # Пакування PEP 621 та опційні екстра-залежності
└── VERSION                  # Єдине джерело правди (v1.29.2)
```

---

## Швидкий старт

```bash
# 1. Налаштуйте портативні змінні середовища (без захардкоджених шляхів)
cp .env.example .env

# 2. Встановіть базові та dev-залежності (додайте [ml] або [onnx] за потреби)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Запустіть легкий набір перевірок (версії, Ed25519-маніфест, приватність)
pytest tests/test_repo_consistency.py tests/test_manifest_integrity.py tests/test_privacy_hygiene.py -v

# 4. Запуск Runtime v1.0 та адаптера (потрібні зовнішні ваги у CGE_DATA_DIR)
python3 morblm_unified_cli.py --info
python3 morblm_unified_cli.py --prompt "347 + 589"
python3 integrations/morblm_companion_adapter.py
```

### Fail-Closed Ed25519 верифікація

Перед завантаженням ваг `MorbLMv1Runtime` перевіряє `artifacts_manifest.json` за допомогою `artifacts_manifest.pub` і `artifacts_manifest.json.sig` (Ed25519), а також звіряє `SHA-256` контрольні суми всіх 4 артефактів (`backbone`, `bundle`, `onnx_l5`, `stage17_3_adv_adapter`).

---

## Обмеження

1. **Стеля open-ended генерації незмінна:** модульні органи не додають нових знань світу замороженому `10.35M` бекбону; відкриті запити ескалюються до більших локальних LLM через `MorbLMCompanionAdapter`.
2. **Залежність `IWS-08` від схеми:** субмілісекундна точність `100%` на `MEM-10` потребує формату `Entity.attr = value`.
3. **Крос-мовний розрив:** `english_paraphrase` становить `25%` у Stage 17.3 через переважно україномовний корпус базової моделі.
4. **Покриття простору (Stage 18.2b):** zero-shot Procrustes-перенесення вимагає покриття цільового підпростору якірними прикладами.

---

## Документація та пов'язані посилання

- **Журнал еволюції `MorbLM`:** [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md)
- **Фундаментальні дослідження (окремий репозиторій):** [`tspitbull1/CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)
- **Препринти та Release Notes:** [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf) · [`docs/preprint_v1_29_1.tex`](docs/preprint_v1_29_1.tex) · [`docs/PREPRINT_v1_29_0_EN.md`](docs/PREPRINT_v1_29_0_EN.md) · [`docs/PREPRINT_v1_29_0.md`](docs/PREPRINT_v1_29_0.md) · [`docs/RELEASE_NOTES_v1_29_1.md`](docs/RELEASE_NOTES_v1_29_1.md) · [`docs/RELEASE_NOTES_v1_29_0.md`](docs/RELEASE_NOTES_v1_29_0.md)
- **Керування проєктом:** [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`LICENSE`](LICENSE)
