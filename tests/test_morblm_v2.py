"""End-to-end test suite for MorbLM v2.0 (ZSU Statutes, Documents, Vision, Video, Ukrainian, Translation,
MorbLM-B v1.0 32K-128K architecture, UltraFast Embodied CPU primitives, and Tier-1 Lapa Fusion Bridge)."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np
from PIL import Image
import torch


def test_v2_zsu_statutes_kb_and_zero_hallucination():
    from morblm.runtime_v2 import MorbLMv2Runtime
    from integrations.morblm_companion_adapter import MorbLMCompanionAdapter
    from scripts.run_stage17_9_open_ended_regression import build_300_suite

    rt = MorbLMv2Runtime(lazy_backbone=True, verify_integrity=False)

    # 1. Exact article lookup via unified router
    res_svs = rt.route_and_answer("ст. 11 СВС")
    assert res_svs["route"] == "zsu_statutes_kb"
    assert res_svs["found"] is True
    assert "11" in res_svs["answer"]

    # 2. Situational inflected query (sentry use of weapons)
    res_sgvs = rt.route_and_answer("Коли чатовому дозволено застосувати зброю за статутом?")
    assert res_sgvs["route"] == "zsu_statutes_kb"
    assert res_sgvs["found"] is True
    assert any(c["statute_code"] == "SGVS" for c in res_sgvs["citations"])

    # 3. Repealed Drill Statute warning MUST be attached
    res_ss = rt.route_and_answer("Що визначає Стройовий статут про військове вітання?")
    assert res_ss["route"] == "zsu_statutes_kb"
    assert res_ss["found"] is True
    assert len(res_ss["legal_warnings"]) >= 1
    assert "2020" in res_ss["legal_warnings"][0]

    # 4. Off-domain query MUST abstain with 0% hallucination
    res_abs = rt.query_zsu_statutes("рецепт борщу зі сметаною")
    assert res_abs["found"] is False
    assert res_abs["answer"] == "ABSTAIN: NOT_FOUND_IN_STATUTES"

    # 5. CompanionAdapter routes ZSU fast without hijacking open-ended chat
    ad = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True, verify_integrity=False)
    r_zsu = ad.handle_message("Що каже ст. 37 СВС про явно злочинний наказ?")
    assert r_zsu["handled"] is True
    assert r_zsu["route"] == "zsu_statutes_kb"
    assert r_zsu["emotion"] == "happy"

    # 6. Zero false-positive ZSU hijacking on all 240 Stage 17.9 open-ended prompts
    open_ended, _ = build_300_suite()
    zsu_fp = sum(1 for q in open_ended if MorbLMv2Runtime.is_zsu_statute_query(q))
    assert zsu_fp == 0

    rt.shutdown()


def test_v2_documents_read_edit_index_and_abstain(tmp_path):
    from morblm.runtime_v2 import MorbLMv2Runtime
    import openpyxl

    rt = MorbLMv2Runtime(lazy_backbone=True, verify_integrity=False)

    # 1. Generate & read Ukrainian DOCX рапорт
    docx_p = tmp_path / "raport.docx"
    rt.generate_docx(
        docx_p,
        title="РАПОРТ",
        sections=[
            ("Суть звернення", "Прошу розглянути питання щодо обслуговування вузла NodeAlpha з лімітом 420 секунд."),
            ("Додаток", "Акт перевірки від 2026-12-20."),
        ],
        metadata={"кому": "Командиру частини", "від": "Інженера"},
    )
    doc_info = rt.read_document(docx_p)
    assert doc_info["format"] == "docx"
    assert "NodeAlpha" in doc_info["full_text"]

    # 2. Safe text replacement with backup + diff
    docx_edited = tmp_path / "raport_v2.docx"
    edit_res = rt.edit_document_replace(docx_p, docx_edited, {"420": "512"})
    assert edit_res["total_replacements"] >= 1
    assert "512" in rt.read_document(docx_edited)["full_text"]

    # 3. XLSX update
    xlsx_p = tmp_path / "metrics.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws["A1"] = "Param"
    ws["B1"] = 100
    wb.save(xlsx_p)
    xlsx_out = tmp_path / "metrics_v2.xlsx"
    rt.plugins.get("doc_editor").update_xlsx_cells(xlsx_p, xlsx_out, "Data", {"B1": 250})
    assert "250" in rt.read_document(xlsx_out)["full_text"]

    # 4. Evidence index search + ABSTAIN
    rt.index_documents(tmp_path)
    hit = rt.search_documents("обслуговування вузла NodeAlpha")
    assert hit["found"] is True
    assert len(hit["citations"]) >= 1

    miss = rt.search_documents("квазар туманності Андромеди 999")
    assert miss["found"] is False
    assert miss["answer"] == "ABSTAIN: NOT_FOUND_IN_DOCUMENTS"

    rt.shutdown()


def test_v2_vision_opsec_exif_frame_reuse_and_video(tmp_path):
    from morblm.runtime_v2 import MorbLMv2Runtime

    rt = MorbLMv2Runtime(lazy_backbone=True, verify_integrity=False)

    # 1. Synthetic JPEG with EXIF GPS tag
    img_arr = np.zeros((160, 240, 3), dtype=np.uint8)
    img_arr[30:130, 40:200] = (200, 120, 40)
    src_jpg = tmp_path / "photo_gps.jpg"
    pil_img = Image.fromarray(img_arr)
    exif = pil_img.getexif()
    exif[34853] = {1: "N", 2: (50.0, 27.0, 0.0)}  # GPSInfo
    pil_img.save(src_jpg, exif=exif)

    # Analyze twice -> 2nd call hits RUA FrameReuseCache!
    a1 = rt.analyze_image(src_jpg, use_frame_cache=True)
    assert a1["width"] == 240 and a1["height"] == 160
    assert a1["has_gps"] is True
    assert a1["frame_reused"] is False

    a2 = rt.analyze_image(src_jpg, use_frame_cache=True)
    assert a2["frame_reused"] is True
    assert rt.frame_reuse_cache.hits >= 1

    # Strip EXIF (OPSEC)
    clean_jpg = tmp_path / "photo_clean.jpg"
    strip_res = rt.strip_image_exif(src_jpg, clean_jpg)
    assert strip_res["verified_clean"] is True
    assert rt.analyze_image(clean_jpg, use_frame_cache=False)["has_gps"] is False

    # Redact region
    redacted_png = tmp_path / "photo_redacted.png"
    rt.redact_image(src_jpg, redacted_png, boxes=[(40, 30, 120, 90)], mode="blackout")
    red_arr = np.array(Image.open(redacted_png))
    assert red_arr[50, 60].sum() == 0

    # 2. Synthetic 3-scene video -> probe, keyframes, timeline memory
    vid_p = tmp_path / "clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(vid_p), fourcc, 10.0, (160, 120))
    colors = [(20, 20, 220), (20, 220, 20), (220, 20, 20)]
    for col in colors:
        frame = np.full((120, 160, 3), col, dtype=np.uint8)
        for _ in range(15):
            writer.write(frame)
    writer.release()

    vid_res = rt.analyze_video(vid_p, out_dir=tmp_path / "kf", run_ocr=False, run_vlm=False, run_asr=False)
    assert vid_res["probe"]["frame_count"] == 45
    assert len(vid_res["timeline"]) >= 3

    rt.shutdown()


def test_v2_ukrainian_nlp_and_glossary_translation():
    from morblm.runtime_v2 import MorbLMv2Runtime
    from morblm.ukrainian import detect_language, extract_structured_entities

    rt = MorbLMv2Runtime(lazy_backbone=True, verify_integrity=False)

    pr = rt.proofread_ukrainian("Привіт  , це   тест тест  м`яч  .")
    assert "м'яч" in pr["corrected"] or "мʼяч" in pr["corrected"]
    assert "тест тест" not in pr["corrected"]

    assert detect_language("Український текст про Статут внутрішньої служби ЗСУ") == "uk"
    assert detect_language("This is an English technical document about inference") == "en"

    ents = extract_structured_entities("Параметр ZephyrRT.ttl_sec = 120 за ст. 11 від 2026-12-22T10:00:00")
    assert len(ents["iso_timestamps"]) == 1
    assert len(ents["statute_refs"]) >= 1

    tr = rt.translate("System status: MorbLM is ready for ЗСУ", src_lang="en", tgt_lang="uk")
    assert "MorbLM" in tr["text"]
    assert "ЗСУ" in tr["text"]

    rt.shutdown()


def test_v2_architecture_speculative_prefix_cache_and_llm_bridge():
    from models.morb.architecture_v2 import MorbLMv2, MorbV2Config, extend_learned_pos_emb
    from models.guppy.model import GuppyConfig, GuppyLM
    from morblm.core import (
        JSONGrammarLogitProcessor,
        LocalLLMFusionBridge,
        PrefixKVCache,
        SharedWeightAsyncObserver,
        SinglePassOrganBus,
        greedy_decode,
        prompt_lookup_speculative_decode,
    )

    torch.manual_seed(7)
    # 1. MorbLM-B v1.0 hybrid local/global GQA + YaRN + MatFormer + KV-cache equivalence
    cfg = MorbV2Config(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        max_seq_len=512,
        sliding_window=16,
        global_attn_every=2,
        mtp_heads=2,
    )
    mdl = MorbLMv2(cfg).eval()
    prompt = torch.randint(0, 256, (1, 16), dtype=torch.long)

    # PrefixKVCache exactness + cache hit
    pkv = PrefixKVCache(max_entries=4)
    full_ids = prompt[0].tolist()
    lg_miss, _, hit1 = pkv.prefill_with_prefix_reuse(mdl, full_ids, prefix_len=10)
    lg_hit, _, hit2 = pkv.prefill_with_prefix_reuse(mdl, full_ids, prefix_len=10)
    with torch.inference_mode():
        lg_ref = mdl(prompt)
    assert hit1 is False and hit2 is True
    assert torch.allclose(lg_hit[:, -1, :], lg_ref[:, -1, :], atol=1e-4)
    assert torch.allclose(lg_miss[:, -1, :], lg_ref[:, -1, :], atol=1e-4)

    # MatFormer 0.5 sub-width slicing
    with torch.inference_mode():
        lg_half = mdl(prompt, active_ffn_ratio=0.5)
    assert lg_half.shape == (1, 16, 256)

    # Prompt-Lookup Speculative Decoding bit-for-bit match vs greedy
    g_out = greedy_decode(mdl, full_ids, max_new_tokens=16)
    s_out = prompt_lookup_speculative_decode(mdl, full_ids, max_new_tokens=16)
    assert s_out.generated_ids == g_out

    # GuppyLM in-memory learned pos_emb extension (256 -> 1024, non-destructive copy)
    guppy = GuppyLM(GuppyConfig()).eval()
    guppy_ext = extend_learned_pos_emb(guppy, 1024, inplace=False)
    assert guppy_ext.pos_emb.weight.shape == (1024, 384)
    assert guppy.pos_emb.weight.shape == (256, 384)  # original untouched

    # 1-pass organ bus
    bus = SinglePassOrganBus(d_model=384, message_bytes=32)
    h = torch.randn(1, 384)
    with torch.inference_mode():
        z = bus.encoder(h)
    msg_bytes = bus.encoder.encode_bytes(z)
    assert len(msg_bytes) == 32

    # Shared-weight async observer
    obs = SharedWeightAsyncObserver(max_workers=1)
    fut = obs.submit("smoke", lambda x: x * 2, 21)
    assert fut.result(timeout=5.0)["result"] == 42
    obs.shutdown(wait=True)

    # Tier-1 Lapa LLM grounding verifier catches fabricated statute articles
    ev = [{"source": "СВС ст. 11", "text": "Військовослужбовець зобов'язаний сумлінно виконувати обов'язки."}]
    ok_chk = LocalLLMFusionBridge.verify_grounded_response("Згідно зі ст. 11 СВС військовослужбовець зобов'язаний...", ev)
    bad_chk = LocalLLMFusionBridge.verify_grounded_response("Згідно зі ст. 11 та ст. 999 СВС...", ev)
    assert ok_chk["grounded"] is True
    assert bad_chk["grounded"] is False
    assert "999" in bad_chk["unverified_articles"]
