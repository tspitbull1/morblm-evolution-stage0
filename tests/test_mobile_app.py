"""Comprehensive end-to-end test suite for MorbLM v2.0 Mobile AI Chat.

Covers:
  - Live ThreadingHTTPServer on ephemeral port (port=0) with temp SQLite + temp uploads dir
  - Chat lifecycle: create, list, Cyrillic ?q= search, rename, export (md & json),
    single chat cascade delete (messages + disk files), and OPSEC delete-all wipe
  - Ukrainian-calibrated Context Usage % accuracy (ok -> warning -> critical & recommend_new_chat),
    profile switching (morblm_native_256, mobile_lapa_4k, mobile_gemma4b_16k), and /compact
  - Core MorbLM v2.0 HTTP flows: arithmetic, ZSU Statutes (active, repealed warning, ABSTAIN),
    multipart EXIF GPS JPEG upload -> strip_exif & redact -> /api/files/{id} verification,
    DOCX generation -> download + doc_index + doc_search, synthetic AVI -> video_analyze,
    Ukrainian proofread & translate
  - --mobile-12gb runtime budget mode (enforce_memory_budget) & POST /api/plugins/unload
  - Static PWA serving (/, /styles.css, /app.js, /manifest.json, /sw.js) + CORS headers
  - Cross-component contract verification between MorbLMBridge.kt, app.js, offline.html, and server.py
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mobile_app.backend.chat_store import compute_context_usage, estimate_tokens
from mobile_app.backend.server import create_server


# ---------------------------------------------------------------------------
# HTTP & Multipart helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, str], bytes]:
    url = base_url.rstrip("/") + path
    hdrs = dict(headers or {})
    data: bytes | None = raw_body
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json; charset=utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, resp_headers, exc.read()


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    expected_status: int | tuple[int, ...] = 200,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    status, headers, raw = _http_request(base_url, method, path, json_body=body)
    allowed = (expected_status,) if isinstance(expected_status, int) else expected_status
    assert status in allowed, f"{method} {path} returned {status} (expected {allowed}): {raw.decode('utf-8', errors='replace')}"
    return status, headers, json.loads(raw.decode("utf-8"))


def _build_multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[str, bytes]:
    boundary = f"----MorbLMTestBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(val.encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, (filename, payload, mime_type) in files.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8")
        )
        chunks.append(payload)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _make_gps_jpeg_bytes(width: int = 200, height: int = 140) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[20:120, 30:170] = (210, 140, 50)
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[271] = "Samsung"  # Make
    exif[272] = "Galaxy S26 Ultra"  # Model
    exif[34853] = {1: "N", 2: (50.0, 27.0, 1.0), 3: "E", 4: (30.0, 31.0, 24.0)}  # GPSInfo
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _make_synthetic_avi_bytes(tmp_path: Path) -> bytes:
    vid_p = tmp_path / "synthetic_test.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(vid_p), fourcc, 10.0, (160, 120))
    colors = [(20, 20, 220), (20, 220, 20), (220, 20, 20)]
    for col in colors:
        frame = np.full((120, 160, 3), col, dtype=np.uint8)
        for _ in range(15):
            writer.write(frame)
    writer.release()
    return vid_p.read_bytes()


# ---------------------------------------------------------------------------
# Live server fixture (ephemeral port, temp SQLite + uploads, mobile_12gb)
# ---------------------------------------------------------------------------

@pytest.fixture()
def mobile_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MORBLM_HTTP_QUIET", "1")
    data_dir = tmp_path / "mobile_data"
    srv = create_server(
        host="127.0.0.1",
        port=0,
        data_dir=data_dir,
        mobile_12gb=True,
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield {
            "base_url": f"http://127.0.0.1:{port}",
            "server": srv,
            "app": srv.app,
            "data_dir": data_dir,
            "uploads_dir": data_dir / "uploads",
        }
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)
        srv.app.shutdown()


# ---------------------------------------------------------------------------
# 1. Static PWA Serving, CORS & Health/Status
# ---------------------------------------------------------------------------

def test_static_pwa_serving_and_cors(mobile_server):
    base = mobile_server["base_url"]

    # Preflight OPTIONS CORS check
    status, headers, _ = _http_request(base, "OPTIONS", "/api/chats")
    assert status == 204
    assert headers.get("access-control-allow-origin") == "*"
    assert "DELETE" in headers.get("access-control-allow-methods", "")
    assert "PATCH" in headers.get("access-control-allow-methods", "")
    assert "Content-Disposition" in headers.get("access-control-expose-headers", "")

    # Static PWA assets
    assets = [
        ("/", "text/html"),
        ("/styles.css", "text/css"),
        ("/app.js", "application/javascript"),
        ("/manifest.json", "application/json"),
        ("/sw.js", "application/javascript"),
        ("/icon.svg", "image/svg+xml"),
    ]
    for path, expected_mime in assets:
        st, hdrs, data = _http_request(base, "GET", path)
        assert st == 200, f"Failed GET {path}: {st}"
        assert expected_mime in hdrs.get("content-type", ""), f"{path}: {hdrs.get('content-type')}"
        assert hdrs.get("access-control-allow-origin") == "*"
        assert len(data) > 50

    # Manifest must be valid JSON
    _, _, manifest_raw = _http_request(base, "GET", "/manifest.json")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    assert manifest.get("background_color", "").lower() == "#000000"
    assert manifest.get("theme_color", "").lower() == "#000000"

    # Health & status
    _, _, health = _http_json(base, "GET", "/api/health")
    assert health["ok"] is True
    assert health["service"] == "morblm-mobile"
    assert health["mobile_12gb"] is True

    _, _, status_data = _http_json(base, "GET", "/api/status")
    assert status_data["ok"] is True
    assert status_data["mobile_12gb"] is True
    assert status_data["ram_mb"] > 0
    assert status_data["zsu_stats"]["statutes_count"] == 4
    assert status_data["zsu_stats"]["articles_count"] >= 100
    assert "mobile_lapa_4k" in status_data["context_profiles"]
    assert "morblm_native_256" in status_data["context_profiles"]


# ---------------------------------------------------------------------------
# 2. Chat Lifecycle: Create, List, Cyrillic Search, Rename, Export, Delete & OPSEC Wipe
# ---------------------------------------------------------------------------

def test_chat_lifecycle_cyrillic_search_export_and_deletion(mobile_server):
    base = mobile_server["base_url"]
    uploads_dir: Path = mobile_server["uploads_dir"]

    # Create two chats
    _, _, c1_resp = _http_json(
        base,
        "POST",
        "/api/chats",
        body={"title": "Статути ЗСУ — Чергування", "context_profile": "mobile_lapa_4k"},
        expected_status=201,
    )
    chat1 = c1_resp["chat"]
    assert chat1["title"] == "Статути ЗСУ — Чергування"
    assert chat1["context_profile"] == "mobile_lapa_4k"
    assert chat1["context_usage"]["max_tokens"] == 4096

    _, _, c2_resp = _http_json(
        base,
        "POST",
        "/api/chats",
        body={"title": "Оперативний Рапорт", "context_profile": "mobile_gemma4b_16k"},
        expected_status=201,
    )
    chat2 = c2_resp["chat"]

    # Send arithmetic + Ukrainian proofread messages into chat2 for export & Cyrillic content search
    _http_json(
        base,
        "POST",
        f"/api/chats/{chat2['id']}/messages",
        body={"content": "347 + 589", "mode": "auto"},
    )
    _http_json(
        base,
        "POST",
        f"/api/chats/{chat2['id']}/messages",
        body={"content": "Запис для журналу звʼязку підрозділу.", "mode": "proofread"},
    )

    # Upload an image into chat1 AND generate a cleaned file so disk files exist for cascade delete test
    ctype, mp_body = _build_multipart(
        {"chat_id": chat1["id"]},
        {"file": ("тест_фото.jpg", _make_gps_jpeg_bytes(), "image/jpeg")},
    )
    st, _, up_raw = _http_request(base, "POST", "/api/upload", raw_body=mp_body, headers={"Content-Type": ctype})
    assert st == 200
    att1 = json.loads(up_raw.decode("utf-8"))["attachment"]
    att1_id = att1["id"]

    # Run strip_exif on att1 so a second file is created under uploads/<chat1_id>/
    _, _, strip_resp = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={"action": "strip_exif", "attachment_id": att1_id, "chat_id": chat1["id"]},
    )
    out_att1_id = strip_resp["output_attachment"]["id"]
    chat1_upload_dir = uploads_dir / chat1["id"]
    assert chat1_upload_dir.is_dir()
    assert len(list(chat1_upload_dir.iterdir())) >= 2

    # List all chats
    _, _, list_all = _http_json(base, "GET", "/api/chats")
    assert len(list_all["chats"]) == 2

    # Case-insensitive Cyrillic search in title (?q=чергування)
    q_title = urllib.parse.quote("чергування")
    _, _, search_title = _http_json(base, "GET", f"/api/chats?q={q_title}")
    assert [c["id"] for c in search_title["chats"]] == [chat1["id"]]

    # Case-insensitive Cyrillic search in message body (?q=ЖУРНАЛУ)
    q_body = urllib.parse.quote("ЖУРНАЛУ")
    _, _, search_body = _http_json(base, "GET", f"/api/chats?q={q_body}")
    assert [c["id"] for c in search_body["chats"]] == [chat2["id"]]

    # Rename chat1
    _, _, ren = _http_json(
        base,
        "PATCH",
        f"/api/chats/{chat1['id']}",
        body={"title": "Архів OPSEC фото"},
    )
    assert ren["chat"]["title"] == "Архів OPSEC фото"

    # Export chat2 as Markdown and JSON
    st_md, hdr_md, md_bytes = _http_request(base, "GET", f"/api/chats/{chat2['id']}/export?fmt=md")
    assert st_md == 200
    assert "text/markdown" in hdr_md.get("content-type", "")
    assert "attachment" in hdr_md.get("content-disposition", "")
    md_text = md_bytes.decode("utf-8")
    assert "# Оперативний Рапорт" in md_text
    assert "936" in md_text

    st_js, hdr_js, js_bytes = _http_request(base, "GET", f"/api/chats/{chat2['id']}/export?fmt=json")
    assert st_js == 200
    assert "application/json" in hdr_js.get("content-type", "")
    exported = json.loads(js_bytes.decode("utf-8"))
    assert exported["chat"]["id"] == chat2["id"]
    assert len(exported["messages"]) == 4
    assert "context_usage" in exported

    # Delete SINGLE chat1 -> verify DB cascade + physical disk files deleted!
    _, _, del1 = _http_json(base, "DELETE", f"/api/chats/{chat1['id']}")
    assert del1["ok"] is True
    assert del1["deleted_chat_id"] == chat1["id"]

    # Chat1 must 404, messages must be gone, files must 404 & be removed from disk
    st_404, _, _ = _http_request(base, "GET", f"/api/chats/{chat1['id']}")
    assert st_404 == 404
    assert mobile_server["app"].store.get_messages(chat1["id"]) == []
    assert not chat1_upload_dir.exists(), "Per-chat upload directory must be removed on chat deletion"
    st_f1, _, _ = _http_request(base, "GET", f"/api/files/{att1_id}")
    st_f2, _, _ = _http_request(base, "GET", f"/api/files/{out_att1_id}")
    assert st_f1 == 404
    assert st_f2 == 404

    # Chat2 still intact; upload a file into chat2 before testing OPSEC wipe
    ctype2, mp_body2 = _build_multipart(
        {"chat_id": chat2["id"]},
        {"file": ("note.txt", "Секретна нотатка".encode("utf-8"), "text/plain")},
    )
    st_u2, _, _ = _http_request(base, "POST", "/api/upload", raw_body=mp_body2, headers={"Content-Type": ctype2})
    assert st_u2 == 200
    assert any(uploads_dir.rglob("*"))

    # OPSEC Delete ALL chats
    _, _, wipe = _http_json(base, "DELETE", "/api/chats")
    assert wipe["ok"] is True
    assert wipe["deleted_count"] == 1

    _, _, list_after = _http_json(base, "GET", "/api/chats")
    assert list_after["chats"] == []
    assert list(uploads_dir.iterdir()) == [], "OPSEC wipe must clear uploads directory completely"


# ---------------------------------------------------------------------------
# 3. Context Usage % Accuracy, Threshold Transitions, Profiles & /compact
# ---------------------------------------------------------------------------

def test_context_usage_thresholds_profiles_and_compaction(mobile_server):
    base = mobile_server["base_url"]
    store = mobile_server["app"].store

    # Unit calibration check: Ukrainian Lapa (~3.8 chars/tok) < Standard BPE (~2.6 chars/tok)
    uk_sample = "Військовослужбовець зобов'язаний свято і непорушно додержуватися Конституції України та законів України. " * 4
    lapa_toks = estimate_tokens(uk_sample, "mobile_lapa_4k")
    gemma_toks = estimate_tokens(uk_sample, "mobile_gemma4b_16k")
    assert lapa_toks < gemma_toks, f"Expected Lapa ({lapa_toks}) < Gemma BPE ({gemma_toks}) for Ukrainian"

    # Exact transition check: ok (<70%) -> warning (70-89.9%) -> critical (>=90% & recommend_new_chat=True)
    # Using morblm_native_256 (max_tokens=256, sys_overhead=24)
    u_ok = compute_context_usage([{"role": "user", "content": "Привіт"}], profile="morblm_native_256")
    assert u_ok["max_tokens"] == 256
    assert u_ok["percent"] < 70.0
    assert u_ok["level"] == "ok"
    assert u_ok["recommend_new_chat"] is False

    # Target ~78% (~200 tokens total -> 200 - 24 - 6 = 170 tokens -> ~442 cyrillic chars at 2.6 chars/tok)
    warn_text = "а" * 440
    u_warn = compute_context_usage([{"role": "user", "content": warn_text}], profile="morblm_native_256")
    assert 70.0 <= u_warn["percent"] < 90.0, f"Unexpected warning percent: {u_warn}"
    assert u_warn["level"] == "warning"

    # Target >=90% (>=231 tokens total -> 231 - 24 - 6 = 201 tokens -> ~560 cyrillic chars)
    crit_text = "б" * 580
    u_crit = compute_context_usage([{"role": "user", "content": crit_text}], profile="morblm_native_256")
    assert u_crit["percent"] >= 90.0, f"Unexpected critical percent: {u_crit}"
    assert u_crit["level"] == "critical"
    assert u_crit["recommend_new_chat"] is True

    # Live HTTP flow: create chat with morblm_native_256 and fill past 90%
    _, _, created = _http_json(
        base,
        "POST",
        "/api/chats",
        body={"title": "Контекст тест", "context_profile": "morblm_native_256"},
        expected_status=201,
    )
    chat_id = created["chat"]["id"]
    assert created["chat"]["context_usage"]["max_tokens"] == 256
    assert created["chat"]["context_usage"]["level"] == "ok"

    # Populate 6 substantive Ukrainian messages directly via store to simulate long conversation cleanly
    sentences = [
        "Перше речення стосується Статуту внутрішньої служби Збройних Сил України та обов'язків солдата.",
        "Друге речення описує порядок несення вартової служби на посту та перевірки чатових розвідним.",
        "Третє речення фіксує результати технічного обслуговування акумуляторів та радіостанцій зв'язку.",
        "Четверте речення нагадує про необхідність видалення EXIF та GPS координат перед пересиланням фото.",
        "П'яте речення містить інструкцію щодо оформлення рапорту у форматі DOCX для командира підрозділу.",
        "Шосте речення підсумовує перевірку журналу обліку та готовність до автономної офлайн-роботи.",
    ]
    for idx, sent in enumerate(sentences):
        role = "user" if idx % 2 == 0 else "assistant"
        store.add_message(chat_id, role, sent + " " + sent)

    _, _, bundle_before = _http_json(base, "GET", f"/api/chats/{chat_id}")
    usage_before = bundle_before["context_usage"]
    assert usage_before["max_tokens"] == 256
    assert usage_before["percent"] >= 90.0
    assert usage_before["level"] == "critical"
    assert usage_before["recommend_new_chat"] is True

    # Profile switching via PATCH: morblm_native_256 -> mobile_lapa_4k -> mobile_gemma4b_16k -> morblm_native_256
    _, _, p_lapa = _http_json(
        base,
        "PATCH",
        f"/api/chats/{chat_id}",
        body={"context_profile": "mobile_lapa_4k"},
    )
    assert p_lapa["chat"]["context_profile"] == "mobile_lapa_4k"
    assert p_lapa["context_usage"]["max_tokens"] == 4096
    assert p_lapa["context_usage"]["percent"] < 70.0
    assert p_lapa["context_usage"]["level"] == "ok"

    _, _, p_gemma = _http_json(
        base,
        "PATCH",
        f"/api/chats/{chat_id}",
        body={"context_profile": "mobile_gemma4b_16k"},
    )
    assert p_gemma["chat"]["context_profile"] == "mobile_gemma4b_16k"
    assert p_gemma["context_usage"]["max_tokens"] == 16384
    assert p_gemma["context_usage"]["percent"] < p_lapa["context_usage"]["percent"]

    # Switch back to morblm_native_256 and run POST /api/chats/{id}/compact
    _http_json(
        base,
        "PATCH",
        f"/api/chats/{chat_id}",
        body={"context_profile": "morblm_native_256"},
    )
    _, _, compacted = _http_json(base, "POST", f"/api/chats/{chat_id}/compact")
    assert compacted["ok"] is True
    assert compacted["after_percent"] < compacted["before_percent"], (
        f"Expected compaction to reduce percent: before={compacted['before_percent']}, after={compacted['after_percent']}"
    )
    assert compacted["context_usage"]["percent"] == compacted["after_percent"]
    assert compacted["messages"][0]["role"] == "system"
    assert len(compacted["messages"]) == 3  # 1 summary + 2 recent turns


# ---------------------------------------------------------------------------
# 4. Core MorbLM v2.0 HTTP Flows: Arithmetic, ZSU, Proofread & Translate
# ---------------------------------------------------------------------------

def test_core_morblm_arithmetic_zsu_proofread_translate(mobile_server):
    base = mobile_server["base_url"]
    _, _, c = _http_json(base, "POST", "/api/chats", body={"title": "MorbLM v2 Core"}, expected_status=201)
    chat_id = c["chat"]["id"]

    # 1. Arithmetic: 347 + 589 -> 936
    _, _, math_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "347 + 589", "mode": "auto"},
    )
    assert "936" in math_res["assistant_message"]["content"]

    # 1b. Casual Ukrainian message in auto mode on clean install (no HTTP 404/500 crash)
    _, _, casual_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "Привіт, як справи?", "mode": "auto"},
    )
    assert casual_res["assistant_message"]["content"].strip() != ""
    assert casual_res["assistant_message"]["route"] != ""

    # 2. ZSU Statutes: ст. 11 СВС
    _, _, svs_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "ст. 11 СВС", "mode": "zsu"},
    )
    asst_svs = svs_res["assistant_message"]
    assert asst_svs["route"] == "zsu_statutes_kb"
    assert "11" in asst_svs["content"]
    assert any(cit.get("statute_code") == "SVS" and str(cit.get("article_num")) == "11" for cit in asst_svs.get("citations", []))

    # 3. Repealed Стройовий статут with legal_warnings
    _, _, ss_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "Що визначає Стройовий статут про військове вітання?", "mode": "zsu"},
    )
    asst_ss = ss_res["assistant_message"]
    assert len(asst_ss.get("legal_warnings", [])) >= 1
    assert "2020" in asst_ss["legal_warnings"][0]

    # 4. Off-domain ZSU query -> ABSTAIN
    _, _, abs_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "рецепт борщу зі сметаною", "mode": "zsu"},
    )
    assert "ABSTAIN" in abs_res["assistant_message"]["content"]

    # 5. Ukrainian proofread
    _, _, pr_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "Привіт  , це   тест тест  м`яч  .", "mode": "proofread"},
    )
    pr_content = pr_res["assistant_message"]["content"]
    assert "тест тест" not in pr_content
    assert ("м'яч" in pr_content) or ("мʼяч" in pr_content)

    # 6. Offline glossary-protected translate
    _, _, tr_res = _http_json(
        base,
        "POST",
        f"/api/chats/{chat_id}/messages",
        body={"content": "System status: MorbLM is ready for ЗСУ", "mode": "translate", "tgt_lang": "uk"},
    )
    tr_content = tr_res["assistant_message"]["content"]
    assert "MorbLM" in tr_content
    assert "ЗСУ" in tr_content


# ---------------------------------------------------------------------------
# 5. Media & Document Pipelines: EXIF GPS Strip, Redact, DOCX, Index/Search, Video
# ---------------------------------------------------------------------------

def test_image_exif_opsec_redact_docx_and_video_flows(mobile_server, tmp_path: Path):
    base = mobile_server["base_url"]
    _, _, c = _http_json(base, "POST", "/api/chats", body={"title": "Media & Docs"}, expected_status=201)
    chat_id = c["chat"]["id"]

    # --- A. Image multipart upload (JPEG with EXIF GPS) -> strip_exif -> download & verify clean ---
    ctype, mp_body = _build_multipart(
        {"chat_id": chat_id},
        {"file": ("поле_gps.jpg", _make_gps_jpeg_bytes(), "image/jpeg")},
    )
    st, _, up_raw = _http_request(base, "POST", "/api/upload", raw_body=mp_body, headers={"Content-Type": ctype})
    assert st == 200
    img_att = json.loads(up_raw.decode("utf-8"))["attachment"]
    assert img_att["kind"] == "image"
    assert img_att["meta"]["has_gps"] is True

    _, _, strip_res = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={"action": "strip_exif", "attachment_id": img_att["id"], "chat_id": chat_id},
    )
    assert strip_res["ok"] is True
    assert strip_res["result"]["verified_clean"] is True
    assert strip_res["result"]["had_gps"] is True
    clean_url = strip_res["download_url"]
    assert clean_url and clean_url.startswith("/api/files/")

    st_dl, _, clean_bytes = _http_request(base, "GET", clean_url)
    assert st_dl == 200
    clean_img = Image.open(io.BytesIO(clean_bytes))
    assert len(clean_img.getexif()) == 0, "Downloaded cleaned JPEG must have 0 EXIF tags (GPS removed)"

    # --- B. Redact tool (blackout) -> download & verify black pixels ---
    _, _, red_res = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={
            "action": "redact",
            "attachment_id": img_att["id"],
            "chat_id": chat_id,
            "params": {"mode": "blackout", "boxes": [[30, 20, 110, 80]]},
        },
    )
    assert red_res["ok"] is True
    st_red, _, red_bytes = _http_request(base, "GET", red_res["download_url"])
    assert st_red == 200
    red_arr = np.array(Image.open(io.BytesIO(red_bytes)))
    # JPEG compression can leave near-zero values (<=5); verify blacked-out center pixel is dark
    assert int(red_arr[50, 70].max()) <= 8, f"Expected blacked-out region, got RGB={red_arr[50, 70]}"

    # --- C. Generate DOCX -> download .docx -> doc_index -> doc_search ---
    _, _, docx_res = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={
            "action": "generate_docx",
            "chat_id": chat_id,
            "params": {
                "title": "РАПОРТ",
                "metadata": {"recipient": "Командиру підрозділу"},
                "sections": [
                    {
                        "heading": "Суть звернення",
                        "text": "Прошу затвердити регламент вузла OrionDelta77 з інтервалом 360 секунд.",
                    }
                ],
            },
        },
    )
    assert docx_res["ok"] is True
    docx_att = docx_res["output_attachment"]
    assert docx_att["filename"].endswith(".docx")

    st_doc, hdr_doc, docx_bytes = _http_request(base, "GET", docx_res["download_url"])
    assert st_doc == 200
    assert "officedocument.wordprocessingml.document" in hdr_doc.get("content-type", "")
    # Verify valid DOCX zip archive containing document.xml with our text
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        xml_text = zf.read("word/document.xml").decode("utf-8")
        assert "OrionDelta77" in xml_text

    # Index generated DOCX and search it
    _, _, idx_res = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={"action": "doc_index", "attachment_id": docx_att["id"], "chat_id": chat_id},
    )
    assert idx_res["ok"] is True

    _, _, search_hit = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={
            "action": "doc_search",
            "chat_id": chat_id,
            "params": {"query": "регламент вузла OrionDelta77"},
        },
    )
    assert search_hit["ok"] is True
    assert search_hit["result"]["found"] is True
    assert "OrionDelta77" in search_hit["summary"]
    assert len(search_hit["citations"]) >= 1

    # --- D. Synthetic AVI upload -> video_analyze keyframes ---
    avi_bytes = _make_synthetic_avi_bytes(tmp_path)
    ctype_v, mp_vid = _build_multipart(
        {"chat_id": chat_id},
        {"file": ("clip_test.avi", avi_bytes, "video/x-msvideo")},
    )
    st_v, _, vid_up_raw = _http_request(base, "POST", "/api/upload", raw_body=mp_vid, headers={"Content-Type": ctype_v})
    assert st_v == 200
    vid_att = json.loads(vid_up_raw.decode("utf-8"))["attachment"]
    assert vid_att["kind"] == "video"

    _, _, va_res = _http_json(
        base,
        "POST",
        "/api/tools/run",
        body={"action": "video_analyze", "attachment_id": vid_att["id"], "chat_id": chat_id},
    )
    assert va_res["ok"] is True
    assert va_res["result"]["probe"]["frame_count"] == 45
    assert len(va_res["result"]["timeline"]) >= 3


# ---------------------------------------------------------------------------
# 6. Mobile 12 GB Mode (enforce_memory_budget) & POST /api/plugins/unload
# ---------------------------------------------------------------------------

def test_mobile_12gb_memory_budget_and_plugin_unload(mobile_server):
    base = mobile_server["base_url"]
    app = mobile_server["app"]

    # Load a lightweight plugin (zsu_statutes) and a heavy plugin (translator) inside runtime executor
    def _load_and_enforce():
        app.rt.plugins.get("zsu_statutes")
        app.rt.plugins.get("translator")
        assert app.rt.plugins.is_loaded("translator")
        budget_report = app.rt.enforce_memory_budget()
        return budget_report, app.rt.plugins.is_loaded("translator")

    report, translator_still_loaded = app._run_rt(_load_and_enforce)
    assert report["mobile_12gb"] is True
    assert report["memory_budget_mb"] == 3072.0
    assert "translator" in report["unloaded"], f"Heavy plugin 'translator' must be unloaded in mobile_12gb mode: {report}"
    assert translator_still_loaded is False

    # Ensure at least zsu_statutes is loaded, then call POST /api/plugins/unload via HTTP
    app._run_rt(lambda: app.rt.plugins.get("zsu_statutes"))
    _, _, unload_res = _http_json(base, "POST", "/api/plugins/unload")
    assert unload_res["ok"] is True
    assert "zsu_statutes" in unload_res["unloaded"]
    assert unload_res["ram_mb"] > 0
    assert app._run_rt(lambda: app.rt.plugins.summary()["counts"].get("loaded", 0)) == 0


# ---------------------------------------------------------------------------
# 7. Cross-Component Contract Verification (MorbLMBridge.kt <-> app.js <-> server.py)
# ---------------------------------------------------------------------------

def test_cross_component_js_bridge_and_schema_contracts():
    bridge_kt = (REPO_ROOT / "mobile_app/android/app/src/main/java/ua/morblm/chat/MorbLMBridge.kt").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "mobile_app/pwa/app.js").read_text(encoding="utf-8")
    offline_html = (REPO_ROOT / "mobile_app/android/app/src/main/assets/offline.html").read_text(encoding="utf-8")

    # 1. Extract all @JavascriptInterface methods from MorbLMBridge.kt
    kt_methods = set(
        re.findall(r"@JavascriptInterface\s+fun\s+([A-Za-z0-9_]+)\s*\(", bridge_kt)
    )
    assert kt_methods, "No @JavascriptInterface methods found in MorbLMBridge.kt"

    # Every method invoked on window.MorbLMNative in app.js and offline.html must exist in MorbLMBridge.kt
    js_calls = set(re.findall(r"window\.MorbLMNative(?:\?\.|\.)([A-Za-z0-9_]+)", app_js))
    offline_calls = set(re.findall(r"window\.MorbLMNative(?:\?\.|\.)([A-Za-z0-9_]+)", offline_html))
    assert js_calls, "Expected window.MorbLMNative calls in app.js"
    assert offline_calls, "Expected window.MorbLMNative calls in offline.html"

    missing_in_kt = (js_calls | offline_calls) - kt_methods
    assert not missing_in_kt, f"Methods called on window.MorbLMNative missing in MorbLMBridge.kt: {missing_in_kt}"

    # 2. Verify app.js handles exact keys emitted by MorbLMBridge.kt & MorbLMv2Runtime / server.py
    assert "available_ram_mb" in app_js, "app.js must read MorbLMBridge.getDeviceInfoJson().available_ram_mb"
    assert "articles_count" in app_js, "app.js must read zsu_stats.articles_count from GET /api/status"
    assert "statutes_count" in app_js, "app.js must read zsu_stats.statutes_count from GET /api/status"
    assert ("rawPlugins.plugins" in app_js or "runtime?.plugins?.plugins" in app_js), (
        "app.js must unwrap nested runtime.plugins.plugins map from GET /api/status"
    )
    assert "article_num" in app_js, "app.js must read ZSU citation.article_num"
    assert "legal_status" in app_js, "app.js must read ZSU citation.legal_status for repealed/active badge"
    assert "c.quote" in app_js, "app.js must read doc_search citation.quote"
    assert "output_attachment" in app_js, "app.js must read server.py output_attachment"
