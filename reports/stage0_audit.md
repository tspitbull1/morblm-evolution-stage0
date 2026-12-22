# MorbLM Evolution Lab — Stage 0: Audit & Baseline Passport

**Статус:** Stage 0 завершено. Ваги моделей ще **не змінювались** і нове навчання **не запускалось** — зафіксовано лише вихідний стан обладнання та моделей.

## 1. Обладнання (CPU-only)
- **Середовище:** Ubuntu Linux, CPU-first (PyTorch FP32)
- **Короткий CPU benchmark:** `50x matmul (512x1024 @ 1024x4096)` = **0.769 s**

## 2. Паспорт моделі (`GuppyLM_baseline.pt` / `MorbLM_v0.3_sft.pt`)
| Параметр | Значення |
|---|---|
| Architecture | Власна GPT-подібна (`custom_gpt`) |
| Total parameters | **10,348,032** (~41.4 MB у FP32) |
| Layers | **6** (`blocks.0` – `blocks.5`) |
| Hidden size | **384** |
| Attention | MHA, fused `qkv` (`[1152, 384]`) + `out` (`[384, 384]`) з bias |
| FFN | 2-шаровий MLP, 2× (`up: [768, 384]`, `down: [384, 768]`) з bias |
| Vocabulary | **4,096** (`tok_emb` + `lm_head` weight tying) |
| Context length | **256 токенів** (`pos_emb.weight: [256, 384]`) |
| Normalization | LayerNorm (`weight` + `bias`) |
| Positional encoding | Learned |
| Precision | `torch.float32` |

## 3. Перевірка родоводу ваг (Lineage Diffs)
- `MorbLM_v0.2.pt` vs `MorbLM_v0.2_LASER_win.pt`: **0** змінених тензорів (файли ідентичні).
- `MorbLM_v0.2_LASER_win.pt` vs `MorbLM_v0.3_sft.pt`: **77** змінених тензорів (повний SFT).
- `GuppyLM_baseline.pt` збережено як незмінний науковий контроль.

## 4. Наступний крок
- **Stage 1 (Behavioral Baseline):** фіксація базових метрик на розділених наборах Train / Validation / Blind до будь-яких нових експериментів.
