# 🧬 Stage 17 Synthesis — Runtime Reliability, Generalization & Protocol Ablation (`v1.29.2`)

Підсумок повної верифікації **MorbLM Runtime v1.0** на замороженому `MorbLM_v0.4b_sft` (`0%` змін базових ваг, CPU-only).

| Етап | Статус | Ключовий результат | Звіт |
|---|---|---|---|
| **Stage 17.1** Runtime Integrity | ✅ PASS | Повна перевірка `SHA-256` backbone + bundle + ONNX pin, безпечний `compare_views()`, строгий `MEM-10` парсер | [`morblm_unified_cli.py`](../morblm_unified_cli.py) |
| **Stage 17.2** Benchmark v2 | ✅ PASS | `1056` запитів (3 seeds): `arith OOD p99=0.0234 ms` (`100%`), `MEM-10 p99=0.3727 ms` (`100%`), RAM `324.5 MB` | [`stage17_2_benchmark_v2.json`](stage17_2_benchmark_v2.json) |
| **Stage 17.3** Semantic Generalization | ✅ PASS | Гібрид `IWS-01 + AdversarialPairAdapter`: `79.17%` → **`87.50%`** (`+8.33 п.п.`), `number_change_only = 100%` | [`stage17_3_semantic_generalization.json`](stage17_3_semantic_generalization.json) |
| **Stage 17.4** Error Propagation | ✅ PASS | `100` сценаріїв (valid + 3 типи збоїв): `error_propagation_rate = 0.0`, `valid_chain = 100%` | [`stage17_4_compositional_error_propagation.json`](stage17_4_compositional_error_propagation.json) |
| **Stage 17.5** Open-Ended Audit | ✅ PASS | `20` діалогових запитів: `false_iwsp_routing = 0.0`, fallback determinism `100%` (`0%` регресії) | [`stage17_5_open_ended_audit.json`](stage17_5_open_ended_audit.json) |
| **Stage 17.6** Protocol Ablation | ⚠️ +12.22 п.п. | `16B=82.78%` → **`32B=94.44%`** → `64B=95.00%` → `128B=95.00%` vs `Random 32B=82.22%` | [`stage17_6_protocol_ablation.json`](stage17_6_protocol_ablation.json) |
