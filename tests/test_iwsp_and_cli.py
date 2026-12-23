import sys
from pathlib import Path
import pytest
"""Smoke tests for Stage 13 iWSP organs (IWS-01/02/03/07/08) and MorbLMUnified routing."""

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.run_iws07_text_bottleneck import SPECS, build_iwsp_addsub, reconstruct_from_spec
from scripts.run_iws08_mem10_hybrid import solve_mem10_item


def test_iws01_equality():
    net = build_iwsp_net()
    with torch.no_grad():
        assert net(torch.tensor([[42.0, 42.0]])).item() > 0.0
        assert net(torch.tensor([[42.0, 43.0]])).item() < 0.0


def test_iws02_max_delta():
    net = build_iwsp_arith()
    with torch.no_grad():
        out = net(torch.tensor([[250.0, 180.0]]))[0]
        assert round(out[0].item()) == 250
        assert round(out[1].item()) == -70


def test_iws03_add_sub():
    net = build_iwsp_addsub()
    with torch.no_grad():
        out = net(torch.tensor([[347.0, 589.0]]))[0]
        assert round(out[0].item()) == 936
        assert round(out[1].item()) == -242


def test_iws07_text_bottleneck_reconstruction():
    rec = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])
    with torch.no_grad():
        out = rec(torch.tensor([[100.0, 25.0]]))[0]
        assert round(out[0].item()) == 125
        assert round(out[1].item()) == 75


def test_iws08_mem10_solver():
    eq_net, arith_net = build_iwsp_net(), build_iwsp_arith()
    msg = (
        "Факти: ZephyrRT.drift_tol = 0.18 о 2027-01-22T10:00:00; "
        "ZephyrRT.drift_tol змінився з 0.18 на 512 о 2027-01-22T17:00:00.\n"
        "Питання: Яке актуальне значення ZephyrRT.drift_tol?"
    )
    assert solve_mem10_item(msg, eq_net, arith_net) == "512"


def test_stage14_4_organ_compiler_sha256_roundtrip():
    from scripts.run_fgl01_sae import SparseAutoencoder
    from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan
    from scripts.run_stage14_4_organ_compiler import compile_spec, organ_sha256, reconstruct_organ_from_spec

    torch.manual_seed(0)
    sae = SparseAutoencoder(d_model=16, expansion=2)
    fids = [1, 4, 7, 12]
    organ = ExtractedFeatureOrgan(sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids])
    with torch.no_grad():
        organ.head.weight.copy_(torch.tensor([[0.25, -0.5, 0.75, -0.125]]))
        organ.head.bias.copy_(torch.tensor([0.1]))
    spec = compile_spec("smoke_task", fids, organ)
    rec = reconstruct_organ_from_spec(spec, sae)
    assert organ_sha256(organ) == organ_sha256(rec)


def test_morblm_v1_runtime_routing():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(lazy_backbone=True)
    assert rt.route_and_answer("347 + 589")["answer"] == "936"
    assert rt.route_and_answer("max(250, 180)")["route"] == "iws01_02_cmp"


def test_morblm_v1_strict_router_ignores_prose():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime._STRICT_ARITH_RE.match("347 + 589") is not None
    assert MorbLMv1Runtime._STRICT_ARITH_RE.match("Дата 2026-12-19 та версія 1+2") is None


def test_morblm_v1_strict_mem10_schema():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime.is_valid_mem10_schema("Факти:\n- A.x = 10\nПитання: Яке A.x?") is True
    assert MorbLMv1Runtime.is_valid_mem10_schema("Сьогодні є Факти: і Питання: без структури") is False


def test_morblm_v1_missing_bundle_compare_views_safe():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(bundle_path="/nonexistent_bundle.pt", lazy_backbone=True, verify_integrity=False)
    res = rt.compare_views("a", "b")
    assert res["error"] == "view_adapter_unavailable"


def test_morblm_companion_adapter_fast_and_escalate():
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    assert ad.handle_message("347 + 589")["answer"] == "936"
    assert ad.handle_message("Привіт, розкажи про Пікачу!")["handled"] is False


def test_morblm_companion_adapter_stage17_3_numeric_conflict():
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    res = ad.handle_message("Параметр Core.ttl = 300.", memory_fact="Факт: Core.ttl = 120.")
    assert res["handled"] is True
    assert res["route"] == "stage17_3_iws01_numeric"
    assert res["emotion"] == "alert"


def test_morblm_v1_ed25519_manifest_tamper_fails_closed(tmp_path, monkeypatch):
    import json
    import morblm_unified_cli as cli
    from morblm_unified_cli import MorbLMv1Runtime

    real_root = cli.ROOT
    manifest_src = real_root / "artifacts_manifest.json"
    sig_src = real_root / "artifacts_manifest.json.sig"
    pub_src = real_root / "artifacts_manifest.pub"
    if not (manifest_src.exists() and sig_src.exists() and pub_src.exists()):
        pytest.skip("Ed25519 manifest files not present in repo root")

    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    data = json.loads(manifest_src.read_text(encoding="utf-8"))
    data["artifacts_sha256"]["backbone"] = "0" * 64
    (fake_root / "artifacts_manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (fake_root / "artifacts_manifest.json.sig").write_text(
        sig_src.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (fake_root / "artifacts_manifest.pub").write_text(
        pub_src.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    monkeypatch.setattr(cli, "ROOT", fake_root)
    rt = MorbLMv1Runtime.__new__(MorbLMv1Runtime)
    rt.model_path = tmp_path / "missing_backbone.pt"
    rt.bundle_path = tmp_path / "missing_bundle.pt"
    rt.data_dir = tmp_path
    rt.backbone_verified = False
    rt.bundle_verified = False

    with pytest.raises(Exception):
        rt._verify_external_manifest()


def test_morblm_v1_mem10_rejects_malformed_lines():
    from morblm_unified_cli import MorbLMv1Runtime

    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120; Core.mode = fast.\nПитання: Яке Core.ttl?"
    ) is True
    # Mixed valid + broken line in Факти:
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120; broken_line_without_equals\nПитання: Яке Core.ttl?"
    ) is False
    # Empty value
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = \nПитання: Яке Core.ttl?"
    ) is False
    # Missing Entity.attr in Питання:
    assert MorbLMv1Runtime.is_valid_mem10_schema(
        "Факти: Core.ttl = 120.\nПитання: Що там взагалі?"
    ) is False


def test_morblm_v1_missing_manifest_fails_closed(tmp_path, monkeypatch):
    import morblm_unified_cli as cli
    from morblm_unified_cli import MorbLMv1Runtime

    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    monkeypatch.setattr(cli, "ROOT", empty_root)

    rt = MorbLMv1Runtime.__new__(MorbLMv1Runtime)
    rt.model_path = tmp_path / "missing_backbone.pt"
    rt.bundle_path = tmp_path / "missing_bundle.pt"
    rt.data_dir = tmp_path
    rt.backbone_verified = False
    rt.bundle_verified = False

    with pytest.raises(FileNotFoundError):
        rt._verify_external_manifest()


def test_morblm_v1_mem10_temporal_transition_full_blind_suite():
    from morblm_unified_cli import MorbLMv1Runtime
    from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions

    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=False)
    suite = build_blind_suite(n_per_cat=30, seed=202612)
    preds = []
    for item in suite:
        assert rt.is_valid_mem10_schema(item["user_msg"]), f"Schema rejected {item['category']}: {item['user_msg']}"
        res = rt.route_and_answer(item["user_msg"])
        assert res["route"] == "iws08_mem10"
        preds.append(res["answer"])
    metrics = score_predictions(suite, preds)
    assert metrics["strict_exact"] == 1.0
    assert metrics["false_accepts"] == 0


def test_iws08_subhour_timeless_and_nonnumeric_mem10():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=False)

    # Sub-hour transition (must not collide under hourly rounding)
    subhour = (
        "Факти: NodeA.ttl = 10 о 2027-01-05T10:00:00; "
        "NodeA.ttl змінився з 10 на 20 о 2027-01-05T10:20:00.\n"
        "Питання: Яке актуальне значення NodeA.ttl?"
    )
    assert rt.route_and_answer(subhour)["answer"] == "20"

    # Timeless bulleted format accepted by schema
    timeless = "Факти:\n- A.x = 10\nПитання: Яке A.x?"
    assert rt.route_and_answer(timeless)["answer"] == "10"

    # Timeless conflict detection
    timeless_conflict = "Факти:\n- A.x = 10\n- A.x = 20\nПитання: Яке A.x?"
    assert rt.route_and_answer(timeless_conflict)["answer"] == "ABSTAIN: CONTESTED_CONFLICT"

    # Non-numeric & trailing dot & negative values
    nonnum = "Факти: Core.ttl = -12.5; Core.mode = fast.\nПитання: Яке Core.mode?"
    assert rt.route_and_answer(nonnum)["answer"] == "fast"
    neg_q = "Факти: Core.ttl = -12.5; Core.mode = fast.\nПитання: Яке Core.ttl?"
    assert rt.route_and_answer(neg_q)["answer"] == "-12.5"


def test_morblm_v1_negative_float_and_large_int_iwsp():
    from morblm_unified_cli import MorbLMv1Runtime

    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=False)

    assert rt.route_and_answer("max(-10, -3)")["answer"] == "max=-3.0, delta=7.0, equal=False"
    assert rt.route_and_answer("max(-5, -10)")["answer"] == "max=-5.0, delta=-5.0, equal=False"
    assert rt.route_and_answer("max(-5, 3)")["answer"] == "max=3.0, delta=8.0, equal=False"
    assert rt.route_and_answer("max(0.1, 0.4)")["answer"] == "max=0.4, delta=0.3, equal=False"
    assert rt.route_and_answer("порівняй(0.0001, 0.0002)")["answer"] == "max=0.0002, delta=0.0001, equal=False"
    assert rt.route_and_answer("порівняй(0.5, 0.5)")["answer"] == "max=0.5, delta=0.0, equal=True"
    assert rt.route_and_answer("9999999 + 9999998")["answer"] == "19999997"
    assert rt.route_and_answer("0.1 + 0.2")["answer"] == "0.3"


def test_morblm_companion_adapter_abstain_emotion_and_small_float_conflict():
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True, verify_integrity=False)

    # MEM-10 ABSTAIN should produce 'confused' emotion, not 'happy'
    abstain_q = "Факти: Node.a = 10 о 2027-01-01T10:00:00.\nПитання: Яке актуальне значення Node.b?"
    res = ad.handle_message(abstain_q)
    assert res["handled"] is True
    assert res["answer"] == "ABSTAIN: INSUFFICIENT_EVIDENCE"
    assert res["emotion"] == "confused"

    # Small decimal numeric conflict must be caught by IWS-01
    res_f = ad.handle_message("Значення drift_tol дорівнює 0.0002.", memory_fact="Факт: drift_tol = 0.0001.")
    assert res_f["handled"] is True
    assert res_f["route"] == "stage17_3_iws01_numeric"
    assert res_f["emotion"] == "alert"


def test_morblm_v1_verify_integrity_only_checks_ed25519_manifest(tmp_path, monkeypatch):
    import json
    import morblm_unified_cli as cli
    from morblm_unified_cli import MorbLMv1Runtime

    real_root = cli.ROOT
    manifest_src = real_root / "artifacts_manifest.json"
    sig_src = real_root / "artifacts_manifest.json.sig"
    pub_src = real_root / "artifacts_manifest.pub"
    if not (manifest_src.exists() and sig_src.exists() and pub_src.exists()):
        pytest.skip("Ed25519 manifest files not present in repo root")

    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    data = json.loads(manifest_src.read_text(encoding="utf-8"))
    data["repo_version"] = "v9.9.9-tampered"
    (fake_root / "artifacts_manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (fake_root / "artifacts_manifest.json.sig").write_text(sig_src.read_text(encoding="utf-8"), encoding="utf-8")
    (fake_root / "artifacts_manifest.pub").write_text(pub_src.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(cli, "ROOT", fake_root)
    rt = MorbLMv1Runtime(lazy_backbone=True, verify_integrity=True)
    res = rt.verify_integrity_only()
    assert res["ok"] is False
    assert res["manifest_verified_ed25519"] is False


def test_guppylm_builtin_architecture_and_kv_cache_equivalence():
    from models.guppy.model import GuppyConfig, GuppyLM

    torch.manual_seed(42)
    cfg = GuppyConfig()
    model = GuppyLM(cfg).eval()

    sd = model.state_dict()
    assert len(sd) == 77
    assert sum(t.numel() for t in sd.values()) == 10_348_032
    assert sum(p.numel() for p in model.parameters()) == 8_775_168
    assert sum(p.numel() for p in model.blocks[0].parameters()) == 1_183_872

    prompt = torch.randint(0, cfg.vocab_size, (1, 24), dtype=torch.long)
    with torch.inference_mode():
        # Uncached greedy 12 tokens
        x_full = prompt.clone()
        toks_uncached = []
        for _ in range(12):
            lg = model(x_full)
            nxt = int(lg[:, -1, :].argmax(dim=-1).item())
            toks_uncached.append(nxt)
            x_full = torch.cat([x_full, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

        # KV-cached greedy 12 tokens
        past = None
        cur = prompt.clone()
        toks_cached = []
        for _ in range(12):
            lg, past = model(cur, past_key_values=past, use_cache=True)
            nxt = int(lg[:, -1, :].argmax(dim=-1).item())
            toks_cached.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long)

        # Verify exact token identity & logit equivalence at final step
        assert toks_cached == toks_uncached
        lg_full_last = model(x_full[:, :-1])[:, -1, :]
        assert torch.allclose(lg[:, -1, :], lg_full_last, atol=1e-4)

