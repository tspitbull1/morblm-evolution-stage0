/* ==========================================================================
   MorbLM v2.0 — Mobile AI Chat PWA Controller
   Samsung Galaxy S26 Ultra · True-Black OLED · 100% Offline Self-Contained
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_KEYS = {
    API_BASE: "morblm_api_base",
    FASOLKA_URL: "morblm_fasolka_url",
    DEFAULT_PROFILE: "morblm_default_profile",
    DEFAULT_CUSTOM_TOKENS: "morblm_default_custom_tokens",
    LAST_CHAT_ID: "morblm_last_chat_id",
  };

  const TERMUX_DEFAULT_URL = "http://127.0.0.1:8765";

  const PROFILE_META = {
    mobile_lapa_4k: { label: "Lapa 4K", tokens: 4096 },
    mobile_gemma4b_16k: { label: "Gemma 16K", tokens: 16384 },
    desktop_lapa_32k: { label: "Fasolka 32K", tokens: 32768 },
    morblm_native_256: { label: "MorbLM 256", tokens: 256 },
    custom: { label: "Custom", tokens: 8192 },
  };

  const MODE_PLACEHOLDERS = {
    auto: "Напишіть запит або прикріпіть файл...",
    zsu: "Запит по Статутах ЗСУ (напр. ст. 11 СВС, ст. 196 СГВС)...",
    docs: "Запит по документах або прикріпіть PDF / DOCX / XLSX...",
    vision: "Прикріпіть фото для OPSEC EXIF, OCR, Redact або VLM...",
    video: "Прикріпіть відео для витягу кадрів або обрізки...",
    translate: "Введіть текст для офлайн-перекладу...",
    proofread: "Введіть український текст для вичитки та правки...",
    tier1_llm: "Прямий запит до Lapa / Gemma (Tier-1 LLM)...",
  };

  const state = {
    chats: [],
    currentChatId: null,
    currentChat: null,
    messages: [],
    contextUsage: {
      used_tokens: 0,
      max_tokens: 4096,
      percent: 0,
      remaining_tokens: 4096,
      level: "ok",
      recommend_new_chat: false,
    },
    mode: "auto",
    tgtLang: "uk",
    stagedAttachment: null,
    isSending: false,
    isUploading: false,
    searchQuery: "",
    serverOnline: false,
    serverStatus: null,
    dismissedWarningKey: null,
    pendingConfirmAction: null,
    renameChatId: null,
    exportChatId: null,
    trimAttachmentId: null,
    defaultProfile: localStorage.getItem(STORAGE_KEYS.DEFAULT_PROFILE) || "mobile_lapa_4k",
    defaultCustomTokens: parseInt(localStorage.getItem(STORAGE_KEYS.DEFAULT_CUSTOM_TOKENS) || "8192", 10) || 8192,
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Utility Helpers ----------

  function formatInt(n) {
    const val = Math.max(0, Math.round(Number(n) || 0));
    return val.toString().replace(/\B(?=(\d{3})+(?!\d))/g, "\u00A0");
  }

  function formatBytes(bytes) {
    const num = Number(bytes) || 0;
    if (num < 1024) return `${num} B`;
    if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
    return `${(num / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatTime(isoOrTs) {
    if (!isoOrTs) return "";
    try {
      const d = typeof isoOrTs === "number"
        ? new Date(isoOrTs > 1e12 ? isoOrTs : isoOrTs * 1000)
        : new Date(isoOrTs);
      if (Number.isNaN(d.getTime())) return "";
      return d.toLocaleTimeString("uk-UA", { hour: "2-digit", minute: "2-digit" });
    } catch (_) {
      return "";
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getApiBase() {
    const stored = (localStorage.getItem(STORAGE_KEYS.API_BASE) || "").trim().replace(/\/+$/, "");
    if (stored) return stored;
    try {
      const nativeUrl = window.MorbLMNative?.getServerUrl?.();
      if (nativeUrl && typeof nativeUrl === "string" && nativeUrl.trim()) {
        const clean = nativeUrl.trim().replace(/\/+$/, "");
        if (clean === window.location.origin) return "";
        return clean;
      }
    } catch (_) {
      // Ignore bridge error outside Android WebView
    }
    if (window.location.protocol === "file:" || window.location.origin === "null") {
      return TERMUX_DEFAULT_URL;
    }
    return "";
  }

  function getDisplayServerUrl() {
    const base = getApiBase();
    if (base) return base;
    if (window.location.origin && window.location.origin !== "null") {
      return window.location.origin;
    }
    return TERMUX_DEFAULT_URL;
  }

  function resolveUrl(path) {
    if (!path) return "";
    if (/^https?:\/\//i.test(path)) return path;
    const base = getApiBase();
    const normPath = path.startsWith("/") ? path : `/${path}`;
    return base ? `${base}${normPath}` : normPath;
  }

  function resolveAbsoluteUrl(path) {
    if (!path) return "";
    if (/^https?:\/\//i.test(path)) return path;
    const base = getApiBase() || (window.location.origin && window.location.origin !== "null" ? window.location.origin : TERMUX_DEFAULT_URL);
    const normPath = path.startsWith("/") ? path : `/${path}`;
    return `${base}${normPath}`;
  }

  function getServerShortLabel() {
    const url = getDisplayServerUrl();
    if (url.includes("127.0.0.1") || url.includes("localhost")) {
      return "📱 Termux (127.0.0.1)";
    }
    try {
      const u = new URL(url);
      return `💻 Fasolka (${u.hostname})`;
    } catch (_) {
      return url;
    }
  }

  function computeContextLevel(usage) {
    const pct = Number(usage?.percent) || 0;
    if (pct >= 90 || usage?.level === "critical") return "critical";
    if (pct >= 70 || usage?.level === "warning") return "warning";
    return "ok";
  }

  function normalizeContextUsage(raw, fallbackProfile) {
    const prof = fallbackProfile || state.currentChat?.context_profile || state.defaultProfile;
    const defaultMax = PROFILE_META[prof]?.tokens || 4096;
    const maxTokens = Math.max(1, Number(raw?.max_tokens) || Number(state.currentChat?.max_context_tokens) || defaultMax);
    const usedTokens = Math.max(0, Number(raw?.used_tokens) || 0);
    const percent = raw?.percent !== undefined
      ? Math.min(100, Math.max(0, Number(raw.percent) || 0))
      : Math.min(100, (usedTokens / maxTokens) * 100);
    const remainingTokens = raw?.remaining_tokens !== undefined
      ? Math.max(0, Number(raw.remaining_tokens) || 0)
      : Math.max(0, maxTokens - usedTokens);
    const level = computeContextLevel({ percent, level: raw?.level });
    const recommendNewChat = Boolean(raw?.recommend_new_chat) || percent >= 85;
    return {
      used_tokens: usedTokens,
      max_tokens: maxTokens,
      percent: Math.round(percent * 10) / 10,
      remaining_tokens: remainingTokens,
      level,
      recommend_new_chat: recommendNewChat,
    };
  }

  function showToast(message, variant = "default", durationMs = 3000) {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast${variant !== "default" ? ` toast-${variant}` : ""}`;
    el.textContent = message;
    container.appendChild(el);
    window.setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(8px)";
      el.style.transition = "all 180ms ease";
      window.setTimeout(() => el.remove(), 200);
    }, durationMs);
  }

  // ---------- HTTP API Helper ----------

  async function apiFetch(path, options = {}) {
    const url = resolveUrl(path);
    const timeoutMs = options.timeoutMs || 120000;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);

    const fetchOpts = {
      method: options.method || "GET",
      headers: Object.assign({}, options.headers || {}),
      signal: controller.signal,
    };

    if (options.body !== undefined) {
      if (options.body instanceof FormData) {
        fetchOpts.body = options.body;
      } else {
        fetchOpts.headers["Content-Type"] = "application/json";
        fetchOpts.body = JSON.stringify(options.body);
      }
    }

    try {
      const resp = await fetch(url, fetchOpts);
      window.clearTimeout(timer);
      const text = await resp.text();
      let data = null;
      if (text) {
        try {
          data = JSON.parse(text);
        } catch (_) {
          data = { raw: text };
        }
      }
      if (!resp.ok) {
        const errMsg = data?.error || data?.detail || data?.message || `HTTP ${resp.status}`;
        const err = new Error(errMsg);
        err.status = resp.status;
        err.data = data;
        throw err;
      }
      return data;
    } catch (err) {
      window.clearTimeout(timer);
      if (err.name === "AbortError") {
        throw new Error("Час очікування відповіді сервера вичерпано");
      }
      throw err;
    }
  }

  // ---------- Safe Markdown-Lite Renderer ----------

  function renderInlineMarkdown(escapedLine) {
    let html = escapedLine;
    // Inline code
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold **text**
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Italic *text*
    html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    return html;
  }

  function renderMarkdownSafe(rawText) {
    const text = String(rawText ?? "");
    if (!text.trim()) return "<p></p>";

    // Extract fenced code blocks before escaping so they render cleanly
    const codeBlocks = [];
    const placeholderText = text.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "", code: code.replace(/\n$/, "") });
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    const lines = placeholderText.split(/\r?\n/);
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
    };

    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      const trimmed = line.trim();

      const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
      if (cbMatch) {
        closeLists();
        const block = codeBlocks[Number(cbMatch[1])];
        out.push(`<pre><code>${escapeHtml(block.code)}</code></pre>`);
        continue;
      }

      if (!trimmed) {
        closeLists();
        continue;
      }

      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        closeLists();
        const lvl = hMatch[1].length;
        out.push(`<h${lvl}>${renderInlineMarkdown(escapeHtml(hMatch[2]))}</h${lvl}>`);
        continue;
      }

      if (trimmed.startsWith("> ")) {
        closeLists();
        out.push(`<blockquote>${renderInlineMarkdown(escapeHtml(trimmed.slice(2)))}</blockquote>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) {
          out.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          out.push("<ul>");
          inUl = true;
        }
        out.push(`<li>${renderInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        if (inUl) {
          out.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          out.push("<ol>");
          inOl = true;
        }
        out.push(`<li>${renderInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }

      closeLists();
      out.push(`<p>${renderInlineMarkdown(escapeHtml(line))}</p>`);
    }

    closeLists();
    return out.join("");
  }

  // ---------- File Download (Android APK DownloadManager or Browser <a>) ----------

  function triggerDownload(urlPath, filename) {
    const absUrl = resolveAbsoluteUrl(urlPath);
    const safeName = filename || "morblm_file";
    try {
      if (window.MorbLMNative && typeof window.MorbLMNative.downloadFile === "function") {
        window.MorbLMNative.downloadFile(absUrl, safeName);
        showToast(`Завантаження: ${safeName}`, "ok");
        return;
      }
    } catch (_) {
      // Fallback to anchor tag below
    }
    const a = document.createElement("a");
    a.href = absUrl;
    a.download = safeName;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast(`Завантаження: ${safeName}`, "ok");
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) {
      // Fallback below
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    ta.remove();
    return ok;
  }

  // ---------- Connection & Status ----------

  function setConnectionState(online, statusData = null) {
    state.serverOnline = online;
    if (statusData) state.serverStatus = statusData;

    const dot = $("conn-status-dot");
    const offlineBanner = $("offline-banner");
    const sub = $("header-subtitle");
    const drawerSub = $("drawer-server-label");

    if (dot) {
      dot.classList.remove("status-online", "status-offline", "status-connecting");
      dot.classList.add(online ? "status-online" : "status-offline");
    }
    if (offlineBanner) {
      offlineBanner.classList.toggle("hidden", online);
    }
    const bannerUrl = $("offline-banner-url");
    if (bannerUrl) {
      bannerUrl.textContent = `Сервер: ${getDisplayServerUrl()}`;
    }

    const label = getServerShortLabel();
    if (drawerSub) drawerSub.textContent = label;

    if (sub) {
      if (!online) {
        sub.textContent = "Немає зв'язку · Перевірте сервер";
      } else {
        const mode12 = state.serverStatus?.mobile_12gb ? " · 12 GB режим" : "";
        const ramStr = state.serverStatus?.ram_mb ? ` · ${Math.round(state.serverStatus.ram_mb)} MB` : "";
        sub.textContent = `${label}${mode12}${ramStr}`;
      }
    }

    renderWelcomeStatusPills();
  }

  function renderWelcomeStatusPills() {
    const wrap = $("welcome-status-pills");
    if (!wrap) return;
    const pills = [];
    if (state.serverOnline) {
      pills.push(`<span class="info-pill">🟢 ${escapeHtml(getServerShortLabel())}</span>`);
      const zsuCount = state.serverStatus?.zsu_stats?.articles_count ?? state.serverStatus?.zsu_stats?.total_articles ?? state.serverStatus?.zsu_stats?.articles;
      if (zsuCount) {
        pills.push(`<span class="info-pill">🛡️ Статути ЗСУ: ${formatInt(zsuCount)} ст.</span>`);
      }
      if (state.serverStatus?.ram_mb) {
        pills.push(`<span class="info-pill">💾 RAM: ${Math.round(state.serverStatus.ram_mb)} MB</span>`);
      }
      if (state.serverStatus?.mobile_12gb) {
        pills.push(`<span class="info-pill">⚡ 12 GB режим</span>`);
      }
    } else {
      pills.push(`<span class="info-pill">🔴 Сервер недоступний</span>`);
    }
    wrap.innerHTML = pills.join("");
  }

  async function refreshServerStatus() {
    try {
      const status = await apiFetch("/api/status", { timeoutMs: 8000 });
      setConnectionState(true, status);
      updateSettingsRamUI(status);
      return status;
    } catch (_) {
      try {
        const health = await apiFetch("/api/health", { timeoutMs: 5000 });
        setConnectionState(Boolean(health?.ok), health);
        return health;
      } catch (err) {
        setConnectionState(false, null);
        return null;
      }
    }
  }

  // ---------- Context Usage UI (User #1 Priority) ----------

  function renderContextIndicator() {
    const usage = normalizeContextUsage(state.contextUsage);
    state.contextUsage = usage;

    const pctRounded = Math.round(usage.percent);
    const levelClass = `level-${usage.level}`;

    // Header pill: "Контекст 24% · 980 / 4 096"
    const pill = $("context-pill");
    const pillText = $("context-pill-text");
    if (pill && pillText) {
      pill.classList.remove("level-ok", "level-warning", "level-critical");
      pill.classList.add(levelClass);
      pillText.textContent = `Контекст ${pctRounded}% · ${formatInt(usage.used_tokens)} / ${formatInt(usage.max_tokens)}`;
    }

    // Slim animated header progress bar
    const track = $("context-progress-track");
    const fill = $("context-progress-fill");
    if (track && fill) {
      track.setAttribute("aria-valuenow", String(pctRounded));
      fill.classList.remove("level-ok", "level-warning", "level-critical");
      fill.classList.add(levelClass);
      fill.style.width = `${Math.min(100, Math.max(0, usage.percent))}%`;
    }

    // Popover breakdown
    const popPct = $("popover-percent");
    const popSummary = $("popover-tokens-summary");
    const popBar = $("popover-bar-fill");
    const popBadge = $("popover-level-badge");
    const popUsed = $("popover-used-val");
    const popRem = $("popover-rem-val");
    const popMax = $("popover-max-val");

    if (popPct) popPct.textContent = `${usage.percent.toFixed(usage.percent >= 10 || usage.percent === 0 ? 0 : 1)}%`;
    if (popSummary) popSummary.textContent = `${formatInt(usage.used_tokens)} / ${formatInt(usage.max_tokens)} токенів`;
    if (popBar) {
      popBar.classList.remove("level-ok", "level-warning", "level-critical");
      popBar.classList.add(levelClass);
      popBar.style.width = `${Math.min(100, Math.max(0, usage.percent))}%`;
    }
    if (popBadge) {
      popBadge.classList.remove("level-ok", "level-warning", "level-critical");
      popBadge.classList.add(levelClass);
      popBadge.textContent = usage.level === "critical" ? "Критично" : usage.level === "warning" ? "Увага" : "Норма";
    }
    if (popUsed) popUsed.textContent = formatInt(usage.used_tokens);
    if (popRem) popRem.textContent = formatInt(usage.remaining_tokens);
    if (popMax) popMax.textContent = formatInt(usage.max_tokens);

    // Highlight active profile in popover
    const activeProfile = state.currentChat?.context_profile || state.defaultProfile;
    document.querySelectorAll("#popover-profiles .profile-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.profile === activeProfile);
    });
    const customRow = $("popover-custom-row");
    const customInput = $("popover-custom-input");
    if (customRow) {
      customRow.classList.toggle("hidden", activeProfile !== "custom");
    }
    if (customInput && activeProfile === "custom" && !customInput.value) {
      customInput.value = String(usage.max_tokens || 8192);
    }

    // Warning banner above composer when >= 80% or recommend_new_chat
    const banner = $("context-warning-banner");
    const bannerText = $("context-warning-text");
    if (banner && bannerText) {
      const shouldWarn = usage.percent >= 80 || usage.recommend_new_chat === true;
      const bucket = usage.percent >= 90 ? "90" : "80";
      const warningKey = `${state.currentChatId || "none"}:${bucket}`;
      if (shouldWarn && state.dismissedWarningKey !== warningKey) {
        banner.classList.remove("hidden", "level-critical");
        if (usage.level === "critical") banner.classList.add("level-critical");
        bannerText.textContent = `⚠️ Контекст заповнено на ${pctRounded}% — рекомендується стиснути історію або відкрити новий чат`;
      } else {
        banner.classList.add("hidden");
      }
    }
  }

  function toggleContextPopover(forceOpen) {
    const pop = $("context-popover");
    const scrim = $("popover-scrim");
    const pill = $("context-pill");
    if (!pop || !scrim) return;
    const isHidden = pop.classList.contains("hidden");
    const open = forceOpen !== undefined ? forceOpen : isHidden;
    pop.classList.toggle("hidden", !open);
    scrim.classList.toggle("hidden", !open);
    if (pill) pill.setAttribute("aria-expanded", String(open));
    if (open) renderContextIndicator();
  }

  async function applyContextProfile(profile, customTokens = null) {
    const payload = { context_profile: profile };
    if (profile === "custom") {
      const num = parseInt(customTokens, 10);
      if (!Number.isFinite(num) || num < 128) {
        showToast("Введіть коректну кількість токенів (від 128)", "warn");
        return;
      }
      payload.max_context_tokens = num;
    } else if (PROFILE_META[profile]) {
      payload.max_context_tokens = PROFILE_META[profile].tokens;
    }

    // Also update local default for future chats
    state.defaultProfile = profile;
    localStorage.setItem(STORAGE_KEYS.DEFAULT_PROFILE, profile);
    if (payload.max_context_tokens && profile === "custom") {
      state.defaultCustomTokens = payload.max_context_tokens;
      localStorage.setItem(STORAGE_KEYS.DEFAULT_CUSTOM_TOKENS, String(payload.max_context_tokens));
    }

    if (!state.currentChatId) {
      state.contextUsage = normalizeContextUsage({
        used_tokens: 0,
        max_tokens: payload.max_context_tokens || 4096,
      }, profile);
      renderContextIndicator();
      showToast(`Профіль: ${PROFILE_META[profile]?.label || profile}`, "ok");
      return;
    }

    try {
      const res = await apiFetch(`/api/chats/${encodeURIComponent(state.currentChatId)}`, {
        method: "PATCH",
        body: payload,
      });
      if (res?.chat) state.currentChat = res.chat;
      if (res?.context_usage) state.contextUsage = normalizeContextUsage(res.context_usage);
      renderContextIndicator();
      await loadChats(state.searchQuery);
      showToast(`Профіль оновлено: ${PROFILE_META[profile]?.label || profile}`, "ok");
    } catch (err) {
      showToast(`Помилка зміни профілю: ${err.message}`, "err");
    }
  }

  async function compactCurrentChat() {
    if (!state.currentChatId) {
      showToast("Немає активного чату для стиснення", "warn");
      return;
    }
    const btns = [$("popover-compact-btn"), $("banner-compact-btn")].filter(Boolean);
    btns.forEach((b) => { b.disabled = true; });
    try {
      const res = await apiFetch(`/api/chats/${encodeURIComponent(state.currentChatId)}/compact`, {
        method: "POST",
      });
      if (Array.isArray(res?.messages)) {
        state.messages = res.messages;
        renderMessages();
      } else {
        await openChat(state.currentChatId, { closeDrawer: false });
      }
      if (res?.context_usage) {
        state.contextUsage = normalizeContextUsage(res.context_usage);
      }
      state.dismissedWarningKey = null;
      renderContextIndicator();
      await loadChats(state.searchQuery);
      toggleContextPopover(false);
      const before = res?.before_percent !== undefined ? Math.round(res.before_percent) : null;
      const after = res?.after_percent !== undefined ? Math.round(res.after_percent) : Math.round(state.contextUsage.percent);
      if (before !== null) {
        showToast(`Контекст стиснуто: ${before}% → ${after}%`, "ok");
      } else {
        showToast(`Контекст стиснуто (${after}%)`, "ok");
      }
    } catch (err) {
      showToast(`Помилка стиснення: ${err.message}`, "err");
    } finally {
      btns.forEach((b) => { b.disabled = false; });
    }
  }

  // ---------- Drawer & Chat Management (User #2 Priority) ----------

  function setDrawerOpen(open) {
    const drawer = $("chat-drawer");
    const scrim = $("drawer-scrim");
    if (!drawer || !scrim) return;
    drawer.classList.toggle("open", open);
    drawer.setAttribute("aria-hidden", String(!open));
    scrim.classList.toggle("hidden", !open);
  }

  async function loadChats(query = "") {
    try {
      const qs = query ? `?q=${encodeURIComponent(query)}` : "";
      const data = await apiFetch(`/api/chats${qs}`, { timeoutMs: 10000 });
      state.chats = Array.isArray(data?.chats) ? data.chats : [];
      if (!state.serverOnline) setConnectionState(true);
      renderChatList();
      return state.chats;
    } catch (err) {
      renderChatList();
      return [];
    }
  }

  function renderChatList() {
    const list = $("chat-list");
    if (!list) return;

    if (!state.chats.length) {
      list.innerHTML = `<div class="chat-list-empty">${
        state.searchQuery
          ? "Чатів за запитом не знайдено."
          : "Поки немає збережених чатів.<br/>Натисніть «+ Новий чат» або напишіть повідомлення."
      }</div>`;
      return;
    }

    list.innerHTML = state.chats.map((chat) => {
      const isActive = chat.id === state.currentChatId;
      const usage = normalizeContextUsage(chat.context_usage, chat.context_profile);
      const pct = Math.round(usage.percent);
      const msgCount = Number(chat.message_count) || 0;
      const title = chat.title || "Новий чат";
      const preview = chat.last_preview || "Порожній чат";

      return `
        <div class="chat-item${isActive ? " active" : ""}" role="listitem" data-chat-id="${escapeHtml(chat.id)}">
          <div class="chat-item-top">
            <span class="chat-item-title" title="${escapeHtml(title)}">${escapeHtml(title)}</span>
            <span class="mini-ctx-pill level-${usage.level}">${pct}%</span>
          </div>
          <div class="chat-item-preview">${escapeHtml(preview)}</div>
          <div class="chat-item-bottom">
            <span class="chat-item-meta">${msgCount} повід.</span>
            <div class="chat-item-actions">
              <button type="button" class="chat-act-btn" data-chat-action="rename" data-chat-id="${escapeHtml(chat.id)}" title="Перейменувати" aria-label="Перейменувати чат">✎</button>
              <button type="button" class="chat-act-btn" data-chat-action="export" data-chat-id="${escapeHtml(chat.id)}" title="Експорт" aria-label="Експортувати чат">⬇</button>
              <button type="button" class="chat-act-btn delete-btn" data-chat-action="delete" data-chat-id="${escapeHtml(chat.id)}" title="Видалити" aria-label="Видалити чат">🗑</button>
            </div>
          </div>
        </div>
      `;
    }).join("");
  }

  async function createNewChat(options = {}) {
    const body = {
      context_profile: options.context_profile || state.defaultProfile || "mobile_lapa_4k",
    };
    if (options.title) body.title = options.title;
    if (body.context_profile === "custom") {
      body.max_context_tokens = state.defaultCustomTokens || 8192;
    }

    const res = await apiFetch("/api/chats", { method: "POST", body });
    const chat = res?.chat || res;
    state.currentChatId = chat.id;
    state.currentChat = chat;
    state.messages = [];
    state.stagedAttachment = null;
    state.dismissedWarningKey = null;
    localStorage.setItem(STORAGE_KEYS.LAST_CHAT_ID, chat.id);

    state.contextUsage = normalizeContextUsage(chat.context_usage || res?.context_usage, chat.context_profile);
    updateHeaderTitle(chat.title || "Новий чат");
    renderAttachmentTray();
    renderMessages();
    renderContextIndicator();
    toggleContextPopover(false);
    if (options.closeDrawer !== false) setDrawerOpen(false);
    await loadChats(state.searchQuery);
    return chat;
  }

  async function openChat(chatId, options = {}) {
    try {
      const data = await apiFetch(`/api/chats/${encodeURIComponent(chatId)}`, { timeoutMs: 12000 });
      state.currentChatId = data.chat?.id || chatId;
      state.currentChat = data.chat || { id: chatId, title: "Чат" };
      state.messages = Array.isArray(data.messages) ? data.messages : [];
      state.contextUsage = normalizeContextUsage(data.context_usage || data.chat?.context_usage, state.currentChat.context_profile);
      state.stagedAttachment = null;
      state.dismissedWarningKey = null;
      localStorage.setItem(STORAGE_KEYS.LAST_CHAT_ID, state.currentChatId);

      updateHeaderTitle(state.currentChat.title || "Новий чат");
      renderAttachmentTray();
      renderMessages();
      renderContextIndicator();
      renderChatList();
      if (options.closeDrawer !== false) setDrawerOpen(false);
    } catch (err) {
      showToast(`Не вдалося відкрити чат: ${err.message}`, "err");
    }
  }

  function updateHeaderTitle(title) {
    const el = $("header-chat-title");
    if (el) el.textContent = title || "Новий чат";
  }

  function promptDeleteChat(chatId) {
    const chat = state.chats.find((c) => c.id === chatId);
    const title = chat?.title || "цей чат";
    openConfirmModal({
      title: "Видалити чат?",
      body: `Чат «${title}», усі повідомлення та завантажені в нього файли буде безповоротно видалено.`,
      confirmText: "🗑 Видалити",
      onConfirm: async () => {
        try {
          await apiFetch(`/api/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });
          showToast("Чат видалено", "ok");
          const wasCurrent = state.currentChatId === chatId;
          await loadChats(state.searchQuery);
          if (wasCurrent) {
            if (state.chats.length > 0) {
              await openChat(state.chats[0].id, { closeDrawer: false });
            } else {
              resetToEmptyState();
            }
          }
        } catch (err) {
          showToast(`Помилка видалення: ${err.message}`, "err");
        }
      },
    });
  }

  function promptDeleteAllChats() {
    openConfirmModal({
      title: "🗑 OPSEC: Видалити всі чати?",
      body: "Увага! Буде безповоротно знищено ВСІ чати, історію повідомлень та завантажені/оброблені файли на сервері. Цю дію неможливо скасувати.",
      confirmText: "Знищити все (OPSEC)",
      onConfirm: async () => {
        try {
          const res = await apiFetch("/api/chats", { method: "DELETE" });
          const count = res?.deleted_count ?? 0;
          resetToEmptyState();
          await loadChats("");
          setDrawerOpen(false);
          showToast(`OPSEC очищення завершено (видалено чатів: ${count})`, "ok");
        } catch (err) {
          showToast(`Помилка очищення: ${err.message}`, "err");
        }
      },
    });
  }

  function resetToEmptyState() {
    state.currentChatId = null;
    state.currentChat = null;
    state.messages = [];
    state.stagedAttachment = null;
    state.dismissedWarningKey = null;
    localStorage.removeItem(STORAGE_KEYS.LAST_CHAT_ID);
    state.contextUsage = normalizeContextUsage({ used_tokens: 0 }, state.defaultProfile);
    updateHeaderTitle("Новий чат");
    renderAttachmentTray();
    renderMessages();
    renderContextIndicator();
    renderChatList();
  }

  function openRenameModal(chatId) {
    const chat = state.chats.find((c) => c.id === chatId);
    state.renameChatId = chatId;
    const input = $("rename-input");
    if (input) {
      input.value = chat?.title || "";
      window.setTimeout(() => {
        input.focus();
        input.select();
      }, 40);
    }
    openModal("rename-modal");
  }

  async function saveRenamedChat() {
    const chatId = state.renameChatId;
    const input = $("rename-input");
    const newTitle = (input?.value || "").trim();
    if (!chatId || !newTitle) {
      showToast("Введіть назву чату", "warn");
      return;
    }
    try {
      const res = await apiFetch(`/api/chats/${encodeURIComponent(chatId)}`, {
        method: "PATCH",
        body: { title: newTitle },
      });
      if (state.currentChatId === chatId) {
        state.currentChat = res?.chat || Object.assign({}, state.currentChat, { title: newTitle });
        updateHeaderTitle(newTitle);
      }
      closeModal("rename-modal");
      await loadChats(state.searchQuery);
      showToast("Назву чату оновлено", "ok");
    } catch (err) {
      showToast(`Помилка перейменування: ${err.message}`, "err");
    }
  }

  function openExportModal(chatId) {
    const chat = state.chats.find((c) => c.id === chatId);
    state.exportChatId = chatId;
    const desc = $("export-chat-name");
    if (desc) {
      desc.textContent = `Експорт чату «${chat?.title || "Чат"}»:`;
    }
    openModal("export-modal");
  }

  function runExport(fmt) {
    const chatId = state.exportChatId;
    if (!chatId) return;
    const chat = state.chats.find((c) => c.id === chatId);
    const slug = (chat?.title || "morblm_chat").replace(/[^\w\u0400-\u04FF-]+/g, "_").slice(0, 40) || "morblm_chat";
    triggerDownload(`/api/chats/${encodeURIComponent(chatId)}/export?fmt=${encodeURIComponent(fmt)}`, `${slug}.${fmt}`);
    closeModal("export-modal");
  }

  // ---------- Messages Rendering ----------

  function extractMessageExtras(msg) {
    const meta = (msg && typeof msg.meta === "object" && msg.meta !== null) ? msg.meta : {};
    const citations = Array.isArray(msg.citations)
      ? msg.citations
      : Array.isArray(meta.citations)
        ? meta.citations
        : Array.isArray(meta.results)
          ? meta.results
          : [];

    let warnings = msg.legal_warnings ?? meta.legal_warnings ?? [];
    if (typeof warnings === "string") warnings = warnings.trim() ? [warnings] : [];
    if (!Array.isArray(warnings)) warnings = [];

    const firstAtt = Array.isArray(msg.attachments) && msg.attachments.length > 0 ? msg.attachments[0] : null;
    const downloadUrl = msg.download_url || meta.download_url || firstAtt?.download_url || meta.attachment?.download_url || null;
    const downloadName = msg.download_filename || firstAtt?.filename || meta.download_filename || meta.filename || meta.attachment?.filename || "morblm_output";

    return { meta, citations, warnings, downloadUrl, downloadName };
  }

  function renderCitationsHtml(citations) {
    if (!citations.length) return "";
    const cards = citations.map((c) => {
      if (typeof c === "string") {
        return `<div class="citation-card"><div class="citation-excerpt">${escapeHtml(c)}</div></div>`;
      }
      const statute = c.statute_code || c.statute || c.file || c.source || "";
      const artNum = c.article_num ?? c.article_number ?? c.article;
      const art = artNum ? `ст. ${artNum}` : "";
      const title = c.title || c.heading || c.filename || "";
      const headText = [statute, art, title].filter(Boolean).join(" · ") || c.citation || "Джерело";
      const status = String(c.legal_status || c.status || "").toLowerCase();
      let statusBadge = "";
      if (status.includes("repeal")) {
        statusBadge = `<span class="citation-status repealed">Втратив чинність</span>`;
      } else if (status === "active") {
        statusBadge = `<span class="citation-status active">Чинний</span>`;
      }
      const excerpt = c.quote || c.excerpt || c.text || c.snippet || c.content || (c.citation && c.citation !== headText ? c.citation : "") || "";
      return `
        <div class="citation-card">
          <div class="citation-head">
            <span>${escapeHtml(headText)}</span>
            ${statusBadge}
          </div>
          ${excerpt ? `<div class="citation-excerpt">${escapeHtml(excerpt.slice(0, 700))}${excerpt.length > 700 ? "…" : ""}</div>` : ""}
        </div>
      `;
    }).join("");

    return `
      <details class="citations-details">
        <summary class="citations-summary">
          <span>📚 Джерела та цитати (${citations.length})</span>
          <span>▾</span>
        </summary>
        <div class="citations-body">${cards}</div>
      </details>
    `;
  }

  function renderSingleMessage(msg, idx) {
    const role = msg.role || "assistant";
    const timeStr = formatTime(msg.created_at);

    if (role === "user") {
      const attachments = Array.isArray(msg.attachments) ? msg.attachments : [];
      const attChips = attachments.map((a) => {
        const name = typeof a === "string" ? a : (a.filename || a.id || "Файл");
        return `<div class="msg-attachment-chip">📎 ${escapeHtml(name)}</div>`;
      }).join("");

      return `
        <article class="msg-row role-user" data-msg-idx="${idx}">
          <div class="msg-bubble">
            ${attChips}
            <div class="msg-content">${renderMarkdownSafe(msg.content)}</div>
          </div>
          ${timeStr ? `<span class="msg-time">${escapeHtml(timeStr)}</span>` : ""}
        </article>
      `;
    }

    if (role === "system") {
      return `
        <article class="msg-row role-system" data-msg-idx="${idx}">
          <div class="msg-bubble">
            <div class="msg-header">
              <span class="msg-route-badge">🗜 Стиснений контекст</span>
              ${timeStr ? `<span class="msg-time">${escapeHtml(timeStr)}</span>` : ""}
            </div>
            <div class="msg-content">${renderMarkdownSafe(msg.content)}</div>
          </div>
        </article>
      `;
    }

    // Assistant message
    const { citations, warnings, downloadUrl, downloadName } = extractMessageExtras(msg);
    const route = msg.route || msg.mode || "morblm";
    const latency = msg.latency_ms !== undefined && msg.latency_ms !== null
      ? `${Number(msg.latency_ms).toFixed(Number(msg.latency_ms) < 100 ? 1 : 0)} ms`
      : null;
    const badgeText = latency ? `${route} · ${latency}` : route;

    const warningsHtml = warnings.length
      ? `<div class="legal-warning-box" role="alert">
          <div class="legal-warning-title">⚠️ Юридичне застереження</div>
          ${warnings.map((w) => `<div>${escapeHtml(w)}</div>`).join("")}
        </div>`
      : "";

    let displayContent = String(msg.content ?? "");
    if (warnings.length && displayContent) {
      let cleaned = displayContent;
      for (const w of warnings) {
        const wTrim = String(w || "").trim();
        if (wTrim && cleaned.trimStart().startsWith(wTrim)) {
          cleaned = cleaned.trimStart().slice(wTrim.length).replace(/^\s*\n+/, "");
        }
      }
      cleaned = cleaned.replace(/^(?:\s*(?:⚠️\s*)?УВАГА\s*\[ПРАВОВИЙ\s+СТАТУС\][^\n]*(?:\n|$))+/i, "").trimStart();
      if (cleaned.trim()) {
        displayContent = cleaned;
      }
    }

    const downloadHtml = downloadUrl
      ? `<div class="msg-download-card">
          <div class="msg-download-info">
            <strong>📎 ${escapeHtml(downloadName)}</strong>
            <small>Готовий файл MorbLM</small>
          </div>
          <button type="button" class="btn-primary btn-sm msg-download-btn" data-download-url="${escapeHtml(downloadUrl)}" data-download-name="${escapeHtml(downloadName)}">⬇ Завантажити</button>
        </div>`
      : "";

    return `
      <article class="msg-row role-assistant" data-msg-idx="${idx}">
        <div class="msg-bubble">
          <div class="msg-header">
            <span class="msg-route-badge">${escapeHtml(badgeText)}</span>
            ${timeStr ? `<span class="msg-time">${escapeHtml(timeStr)}</span>` : ""}
          </div>
          ${warningsHtml}
          <div class="msg-content">${renderMarkdownSafe(displayContent)}</div>
          ${renderCitationsHtml(citations)}
          ${downloadHtml}
          <div class="msg-footer">
            <button type="button" class="msg-action-btn msg-copy-btn" data-msg-idx="${idx}">📋 Копіювати</button>
          </div>
        </div>
      </article>
    `;
  }

  function renderMessages(scrollToBottom = true) {
    const welcome = $("welcome-screen");
    const list = $("messages-list");
    if (!welcome || !list) return;

    const hasMessages = state.messages.length > 0;
    welcome.classList.toggle("hidden", hasMessages);
    list.classList.toggle("hidden", !hasMessages);

    if (!hasMessages) {
      list.innerHTML = "";
      return;
    }

    list.innerHTML = state.messages.map((m, i) => renderSingleMessage(m, i)).join("");

    if (scrollToBottom) {
      scrollMessagesToBottom();
    }
  }

  function appendThinkingBubble(label = "MorbLM обробляє запит...") {
    const welcome = $("welcome-screen");
    const list = $("messages-list");
    if (welcome) welcome.classList.add("hidden");
    if (list) list.classList.remove("hidden");

    removeThinkingBubble();
    const el = document.createElement("article");
    el.id = "thinking-bubble";
    el.className = "msg-row role-assistant";
    el.innerHTML = `
      <div class="msg-bubble">
        <div class="typing-indicator">
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span>${escapeHtml(label)}</span>
        </div>
      </div>
    `;
    list.appendChild(el);
    scrollMessagesToBottom();
  }

  function removeThinkingBubble() {
    const el = $("thinking-bubble");
    if (el) el.remove();
  }

  function scrollMessagesToBottom() {
    const scroller = $("messages-scroll");
    if (!scroller) return;
    const snap = () => {
      if (typeof scroller.scrollTo === "function") {
        scroller.scrollTo({ top: scroller.scrollHeight, behavior: "auto" });
      }
      scroller.scrollTop = scroller.scrollHeight;
    };
    snap();
    window.requestAnimationFrame(() => {
      snap();
      window.requestAnimationFrame(snap);
    });
  }

  // ---------- Modes & Attachments ----------

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll("#mode-bar .mode-chip").forEach((chip) => {
      const active = chip.dataset.mode === mode;
      chip.classList.toggle("active", active);
      chip.setAttribute("aria-selected", String(active));
    });
    const translateRow = $("translate-options");
    if (translateRow) {
      translateRow.classList.toggle("hidden", mode !== "translate");
    }
    const input = $("message-input");
    if (input) {
      input.placeholder = MODE_PLACEHOLDERS[mode] || MODE_PLACEHOLDERS.auto;
    }
  }

  function detectHasGps(att) {
    if (!att) return false;
    if (typeof att.has_gps === "boolean") return att.has_gps;
    if (typeof att.meta?.has_gps === "boolean") return att.meta.has_gps;
    if (att.summary && typeof att.summary === "object" && typeof att.summary.has_gps === "boolean") {
      return att.summary.has_gps;
    }
    if (typeof att.summary === "string") {
      const s = att.summary.toLowerCase();
      if (
        s.includes("gps") &&
        !s.includes("відсутній") &&
        !s.includes("no gps") &&
        !s.includes("без gps") &&
        !s.includes("gps: false") &&
        !s.includes("gps: ні")
      ) {
        return true;
      }
    }
    return false;
  }

  function getAttachmentSummaryText(att) {
    if (!att) return "";
    if (typeof att.summary === "string" && att.summary.trim()) return att.summary.trim();
    if (att.summary && typeof att.summary === "object") {
      const parts = [];
      if (att.summary.width && att.summary.height) parts.push(`${att.summary.width}×${att.summary.height}`);
      if (att.summary.format) parts.push(att.summary.format);
      if (att.summary.pages) parts.push(`${att.summary.pages} стор.`);
      if (att.summary.duration_sec) parts.push(`${Number(att.summary.duration_sec).toFixed(1)} с`);
      if (att.summary.has_gps) parts.push("Виявлено GPS-координати!");
      if (parts.length) return parts.join(" · ");
    }
    return "Файл готовий до 1-tap дій або запиту";
  }

  function buildAttachmentActions(att, hasGps) {
    const kind = String(att?.kind || "other").toLowerCase();
    if (kind === "image") {
      return [
        { action: "strip_exif", label: "🛡️ Очистити EXIF/GPS", danger: hasGps },
        { action: "ocr", label: "🔤 OCR" },
        { action: "redact", label: "⬛ Замалювати (Redact)" },
        { action: "enhance", label: "✨ Покращити" },
        { action: "vlm_describe", label: "👁 Опис VLM" },
        { action: "deskew", label: "📐 Вирівняти" },
        { action: "convert_pdf", label: "📑 У PDF" },
      ];
    }
    if (kind === "document") {
      return [
        { action: "doc_read", label: "📖 Прочитати" },
        { action: "doc_index", label: "🔎 Індексувати" },
        { action: "translate_doc_uk", label: "🌐 Перекласти UK" },
      ];
    }
    if (kind === "video") {
      return [
        { action: "video_analyze", label: "🎬 Витягти ключові кадри" },
        { action: "video_trim_modal", label: "✂️ Обрізати" },
      ];
    }
    return [
      { action: "doc_read", label: "📖 Прочитати" },
    ];
  }

  function renderAttachmentTray() {
    const tray = $("attachment-tray");
    if (!tray) return;
    const att = state.stagedAttachment;
    if (!att) {
      tray.classList.add("hidden");
      tray.classList.remove("has-gps");
      return;
    }

    const hasGps = detectHasGps(att);
    const kind = String(att.kind || "other").toLowerCase();
    const kindIcon = kind === "image" ? "📷" : kind === "video" ? "🎬" : kind === "document" ? "📄" : "📎";

    tray.classList.remove("hidden");
    tray.classList.toggle("has-gps", hasGps);

    $("attachment-kind-icon").textContent = kindIcon;
    $("attachment-name").textContent = att.filename || "Файл";
    $("attachment-size").textContent = formatBytes(att.size_bytes);
    $("attachment-gps-badge").classList.toggle("hidden", !hasGps);
    $("attachment-summary").textContent = getAttachmentSummaryText(att);

    const actionsEl = $("attachment-actions");
    const actions = buildAttachmentActions(att, hasGps);
    actionsEl.innerHTML = actions.map((a) => `
      <button type="button" class="action-chip${a.danger ? " action-chip-danger" : ""}" data-tool-action="${escapeHtml(a.action)}">
        ${escapeHtml(a.label)}
      </button>
    `).join("");
  }

  async function handleFileSelected(file) {
    if (!file || state.isUploading) return;
    state.isUploading = true;
    const attachBtn = $("attach-btn");
    if (attachBtn) attachBtn.disabled = true;
    showToast(`Завантаження ${file.name}...`);

    try {
      if (!state.currentChatId) {
        await createNewChat({ closeDrawer: false });
      }
      const fd = new FormData();
      fd.append("file", file, file.name);
      if (state.currentChatId) fd.append("chat_id", state.currentChatId);

      const res = await apiFetch("/api/upload", {
        method: "POST",
        body: fd,
        timeoutMs: 120000,
      });

      const att = res?.attachment || res;
      state.stagedAttachment = att;

      // Auto-select relevant mode hint if currently in auto
      if (state.mode === "auto") {
        if (att.kind === "image") setMode("vision");
        else if (att.kind === "video") setMode("video");
        else if (att.kind === "document") setMode("docs");
      }

      renderAttachmentTray();
      if (detectHasGps(att)) {
        showToast("⚠️ OPSEC: у фото виявлено GPS в EXIF! Натисніть «Очистити EXIF/GPS»", "err", 5000);
      } else {
        showToast(`Файл прикріплено: ${att.filename}`, "ok");
      }
    } catch (err) {
      showToast(`Помилка завантаження: ${err.message}`, "err");
    } finally {
      state.isUploading = false;
      if (attachBtn) attachBtn.disabled = false;
      const fileInput = $("file-input");
      if (fileInput) fileInput.value = "";
    }
  }

  async function runToolAction(action, params = {}, overrideAttachmentId = null) {
    if (state.isSending) return;

    if (action === "video_trim_modal") {
      state.trimAttachmentId = overrideAttachmentId || state.stagedAttachment?.id || null;
      openModal("trim-modal");
      return;
    }

    const attachmentId = overrideAttachmentId !== null ? overrideAttachmentId : (state.stagedAttachment?.id || null);

    // Special convenience: translate uploaded document into Ukrainian via message pipeline or tool
    if (action === "translate_doc_uk" && attachmentId) {
      await sendMessage("Переклади цей документ українською мовою", {
        mode: "translate",
        tgt_lang: "uk",
        attachment_id: attachmentId,
        action: "translate",
      });
      return;
    }

    state.isSending = true;
    updateSendButtonState();

    try {
      if (!state.currentChatId) {
        await createNewChat({ closeDrawer: false });
      }

      const labelMap = {
        strip_exif: "🛡️ Очищення EXIF/GPS метаданих...",
        ocr: "🔤 Розпізнавання тексту (OCR)...",
        redact: "⬛ Замальовування чутливих ділянок (Redact)...",
        enhance: "✨ Покращення зображення...",
        deskew: "📐 Вирівнювання сторінки...",
        convert_pdf: "📑 Конвертація у PDF...",
        vlm_describe: "👁 Опис зображення (VLM)...",
        doc_read: "📖 Читання документа...",
        doc_index: "🔎 Індексація документа...",
        video_analyze: "🎬 Аналіз та витяг ключових кадрів...",
        video_trim: "✂️ Обрізка відео...",
        generate_docx: "📄 Генерація DOCX-документа...",
      };
      appendThinkingBubble(labelMap[action] || `Виконання інструменту ${action}...`);

      const body = {
        action,
        chat_id: state.currentChatId,
        params: Object.assign({}, params),
      };
      if (attachmentId) body.attachment_id = attachmentId;

      if (action === "redact" && !body.params.mode) {
        body.params.mode = "blackout";
      }

      const res = await apiFetch("/api/tools/run", {
        method: "POST",
        body,
        timeoutMs: 180000,
      });

      removeThinkingBubble();

      if (res?.assistant_message) {
        // Ensure download_url & filename from top-level response are propagated onto message
        if (res.download_url && !res.assistant_message.download_url) {
          res.assistant_message.download_url = res.download_url;
        }
        if (res.output_attachment?.filename && !res.assistant_message.download_filename) {
          res.assistant_message.download_filename = res.output_attachment.filename;
        }
        state.messages.push(res.assistant_message);
      } else {
        const text = res?.text || res?.summary || res?.message || JSON.stringify(res, null, 2);
        const outAtt = res?.output_attachment || res?.attachment || null;
        state.messages.push({
          role: "assistant",
          content: text,
          route: `tool:${action}`,
          latency_ms: res?.latency_ms,
          download_url: res?.download_url || outAtt?.download_url || null,
          download_filename: outAtt?.filename || res?.filename || null,
          meta: res,
          created_at: new Date().toISOString(),
        });
      }

      if (res?.context_usage) {
        state.contextUsage = normalizeContextUsage(res.context_usage);
      }

      // If EXIF was stripped, clear GPS warning on staged attachment
      if (action === "strip_exif" && state.stagedAttachment) {
        state.stagedAttachment.has_gps = false;
        if (state.stagedAttachment.meta) state.stagedAttachment.meta.has_gps = false;
        renderAttachmentTray();
        showToast("🛡️ EXIF/GPS успішно очищено!", "ok");
      } else if (res?.download_url || res?.assistant_message?.download_url) {
        showToast("Готово! Файл доступний для завантаження", "ok");
      }

      renderMessages(true);
      renderContextIndicator();
      scrollMessagesToBottom();
      await loadChats(state.searchQuery);
    } catch (err) {
      removeThinkingBubble();
      showToast(`Помилка інструменту: ${err.message}`, "err");
    } finally {
      state.isSending = false;
      updateSendButtonState();
    }
  }

  // ---------- Sending Chat Messages ----------

  async function sendMessage(overrideText = null, extraPayload = {}) {
    if (state.isSending) return;
    const input = $("message-input");
    const content = (overrideText !== null ? overrideText : (input?.value || "")).trim();
    const att = state.stagedAttachment;

    if (!content && !att) return;

    state.isSending = true;
    updateSendButtonState();

    const effectiveContent = content || `Проаналізуй прикріплений файл: ${att.filename}`;
    const mode = extraPayload.mode || state.mode || "auto";

    if (overrideText === null && input) {
      input.value = "";
      autoResizeTextarea();
    }

    try {
      if (!state.currentChatId) {
        await createNewChat({ closeDrawer: false });
      }

      // Optimistic user bubble
      const tempUserMsg = {
        role: "user",
        content: effectiveContent,
        attachments: att ? [{ id: att.id, filename: att.filename }] : [],
        created_at: new Date().toISOString(),
      };
      state.messages.push(tempUserMsg);
      renderMessages();
      appendThinkingBubble(mode === "tier1_llm" ? "🧠 Генерація відповіді (Tier-1 LLM)..." : "⚡ MorbLM v2.0 думає...");

      const payload = {
        content: effectiveContent,
        mode,
        use_tier1_llm: mode === "tier1_llm",
      };
      if (mode === "translate") {
        payload.tgt_lang = extraPayload.tgt_lang || state.tgtLang || "uk";
      }
      if (extraPayload.attachment_id || att?.id) {
        payload.attachment_id = extraPayload.attachment_id || att.id;
      }
      if (extraPayload.action) {
        payload.action = extraPayload.action;
      }

      const res = await apiFetch(`/api/chats/${encodeURIComponent(state.currentChatId)}/messages`, {
        method: "POST",
        body: payload,
        timeoutMs: 180000,
      });

      removeThinkingBubble();

      // Replace optimistic user message with canonical backend user_message
      state.messages.pop();
      if (res?.user_message) {
        state.messages.push(res.user_message);
      } else {
        state.messages.push(tempUserMsg);
      }
      if (res?.assistant_message) {
        state.messages.push(res.assistant_message);
      }

      if (res?.context_usage) {
        state.contextUsage = normalizeContextUsage(res.context_usage);
      }

      // Clear staged attachment after sending with message
      if (att) {
        state.stagedAttachment = null;
        renderAttachmentTray();
      }

      renderMessages(true);
      renderContextIndicator();
      scrollMessagesToBottom();

      // Refresh chats list (auto-title from first message updates header & drawer!)
      const chats = await loadChats(state.searchQuery);
      const updated = chats.find((c) => c.id === state.currentChatId);
      if (updated) {
        state.currentChat = updated;
        updateHeaderTitle(updated.title || "Чат");
      }
    } catch (err) {
      removeThinkingBubble();
      showToast(`Помилка відправки: ${err.message}`, "err", 4200);
    } finally {
      state.isSending = false;
      updateSendButtonState();
    }
  }

  function autoResizeTextarea() {
    const ta = $("message-input");
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(150, Math.max(44, ta.scrollHeight))}px`;
  }

  function updateSendButtonState() {
    const btn = $("send-btn");
    const ta = $("message-input");
    if (!btn) return;
    const hasText = Boolean((ta?.value || "").trim());
    const hasAtt = Boolean(state.stagedAttachment);
    btn.disabled = state.isSending || (!hasText && !hasAtt);
  }

  // ---------- Modals Management ----------

  function openModal(id) {
    const el = $(id);
    if (el) el.classList.remove("hidden");
  }

  function closeModal(id) {
    const el = $(id);
    if (el) el.classList.add("hidden");
  }

  function openConfirmModal({ title, body, confirmText, onConfirm }) {
    $("confirm-title").textContent = title;
    $("confirm-body").textContent = body;
    $("confirm-ok-btn").textContent = confirmText || "Підтвердити";
    state.pendingConfirmAction = onConfirm;
    openModal("confirm-modal");
  }

  // ---------- Settings Modal & Connection Switcher ----------

  function getNativeDeviceInfo() {
    try {
      const raw = window.MorbLMNative?.getDeviceInfoJson?.();
      if (!raw) return null;
      return typeof raw === "string" ? JSON.parse(raw) : raw;
    } catch (_) {
      return null;
    }
  }

  function updateSettingsRamUI(statusData) {
    const ramServer = $("settings-ram-server");
    const ramDevice = $("settings-ram-device");
    const zsuInfo = $("settings-zsu-info");
    const pluginsList = $("settings-plugins-list");

    if (ramServer) {
      if (statusData?.ram_mb !== undefined) {
        ramServer.textContent = `${Number(statusData.ram_mb).toFixed(1)} MB`;
      } else {
        ramServer.textContent = "—";
      }
    }

    const dev = getNativeDeviceInfo();
    if (ramDevice) {
      const parts = [];
      if (dev?.model) parts.push(dev.model);
      const availMb = dev?.available_ram_mb ?? dev?.avail_ram_mb ?? dev?.availableRamMb;
      const totalMb = dev?.total_ram_mb ?? dev?.totalRamMb;
      if (availMb !== undefined && totalMb !== undefined && Number(totalMb) > 0) {
        parts.push(`Вільно ${(Number(availMb) / 1024).toFixed(1)} / ${(Number(totalMb) / 1024).toFixed(1)} GB`);
      }
      if (statusData?.mobile_12gb) parts.push("12 GB режим");
      ramDevice.textContent = parts.length ? parts.join(" · ") : "Веб-браузер / PWA";
    }

    if (zsuInfo) {
      const stats = statusData?.zsu_stats;
      if (stats) {
        const total = stats.articles_count ?? stats.total_articles ?? stats.articles ?? "—";
        const countStatutes = stats.statutes_count ?? (Array.isArray(stats.statutes) ? stats.statutes.length : (stats.statute_count ?? 4));
        zsuInfo.textContent = `${total} статей (${countStatutes} статути)`;
      } else {
        zsuInfo.textContent = "Офлайн SQLite";
      }
    }

    if (pluginsList) {
      const rawPlugins = statusData?.runtime?.plugins || statusData?.plugins || null;
      const pluginsObj = (rawPlugins && typeof rawPlugins === "object" && !Array.isArray(rawPlugins) && rawPlugins.plugins && typeof rawPlugins.plugins === "object")
        ? rawPlugins.plugins
        : rawPlugins;
      if (pluginsObj && typeof pluginsObj === "object") {
        const entries = Array.isArray(pluginsObj)
          ? pluginsObj.map((p) => [p.name || String(p), p.state || p.loaded])
          : Object.entries(pluginsObj);
        pluginsList.innerHTML = entries.map(([name, info]) => {
          const isLoaded = info === true || info === "loaded" || info?.state === "loaded" || info?.loaded === true;
          return `<span class="plugin-tag${isLoaded ? " loaded" : ""}">${isLoaded ? "● " : "○ "}${escapeHtml(name)}</span>`;
        }).join("");
      } else {
        pluginsList.innerHTML = "";
      }
    }
  }

  function syncSettingsModalState() {
    const currentUrl = getApiBase();
    const urlInput = $("server-url-input");
    if (urlInput) urlInput.value = currentUrl;

    const isTermux = !currentUrl || currentUrl.includes("127.0.0.1") || currentUrl.includes("localhost");
    $("preset-termux-btn")?.classList.toggle("active", isTermux);
    $("preset-fasolka-btn")?.classList.toggle("active", !isTermux);

    const hasNative = Boolean(window.MorbLMNative);
    $("native-bridge-controls")?.classList.toggle("hidden", !hasNative);

    document.querySelectorAll("#settings-profiles .profile-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.profile === state.defaultProfile);
    });
    const customRow = $("settings-custom-row");
    const customInput = $("settings-custom-input");
    if (customRow) customRow.classList.toggle("hidden", state.defaultProfile !== "custom");
    if (customInput) customInput.value = String(state.defaultCustomTokens || 8192);

    $("ping-result")?.classList.add("hidden");
  }

  async function openSettingsModal() {
    setDrawerOpen(false);
    syncSettingsModalState();
    openModal("settings-modal");
    const status = await refreshServerStatus();
    updateSettingsRamUI(status);
  }

  async function testServerConnection() {
    const rawUrl = ($("server-url-input")?.value || "").trim().replace(/\/+$/, "");
    const targetBase = rawUrl || (window.location.origin !== "null" ? window.location.origin : TERMUX_DEFAULT_URL);
    const resultEl = $("ping-result");
    if (!resultEl) return;

    resultEl.className = "ping-result";
    resultEl.textContent = `Перевірка ${targetBase}...`;
    resultEl.classList.remove("hidden");

    const t0 = performance.now();
    try {
      const resp = await fetch(`${targetBase}/api/health`, { method: "GET" });
      const ms = Math.round(performance.now() - t0);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      resultEl.className = "ping-result ok";
      resultEl.textContent = `✓ З'єднання успішне (${ms} ms) · ${data.service || "morblm"} v${data.version || "2.0"}${data.mobile_12gb ? " · 12 GB режим" : ""}`;
    } catch (err) {
      resultEl.className = "ping-result err";
      resultEl.textContent = `✕ Немає відповіді від ${targetBase}: ${err.message}`;
    }
  }

  async function saveServerSettings() {
    const rawUrl = ($("server-url-input")?.value || "").trim().replace(/\/+$/, "");
    if (rawUrl && !/^https?:\/\//i.test(rawUrl)) {
      showToast("URL має починатися з http:// або https://", "warn");
      return;
    }

    if (rawUrl) {
      localStorage.setItem(STORAGE_KEYS.API_BASE, rawUrl);
      if (!rawUrl.includes("127.0.0.1") && !rawUrl.includes("localhost")) {
        localStorage.setItem(STORAGE_KEYS.FASOLKA_URL, rawUrl);
      }
    } else {
      localStorage.removeItem(STORAGE_KEYS.API_BASE);
    }

    // Save default profile too
    localStorage.setItem(STORAGE_KEYS.DEFAULT_PROFILE, state.defaultProfile);
    if (state.defaultProfile === "custom") {
      const ct = parseInt($("settings-custom-input")?.value || "8192", 10);
      if (Number.isFinite(ct) && ct >= 128) {
        state.defaultCustomTokens = ct;
        localStorage.setItem(STORAGE_KEYS.DEFAULT_CUSTOM_TOKENS, String(ct));
      }
    }

    // Sync to Android native APK if running inside WebView
    try {
      const effectiveUrl = rawUrl || TERMUX_DEFAULT_URL;
      if (window.MorbLMNative && typeof window.MorbLMNative.setServerUrl === "function") {
        window.MorbLMNative.setServerUrl(effectiveUrl);
      }
    } catch (_) {
      // Non-fatal outside Android WebView
    }

    closeModal("settings-modal");
    showToast(`Сервер збережено: ${getServerShortLabel()}`, "ok");
    await bootstrapData();
  }

  async function unloadHeavyPlugins() {
    const btn = $("unload-plugins-btn");
    if (btn) btn.disabled = true;
    try {
      const res = await apiFetch("/api/plugins/unload", { method: "POST" });
      const unloaded = Array.isArray(res?.unloaded) ? res.unloaded : [];
      const ramStr = res?.ram_mb !== undefined ? ` · RAM: ${Math.round(res.ram_mb)} MB` : "";
      showToast(
        unloaded.length
          ? `🧹 Вивантажено (${unloaded.length}): ${unloaded.join(", ")}${ramStr}`
          : `🧹 Важкі плагіни очищено${ramStr}`,
        "ok",
        4000
      );
      const status = await refreshServerStatus();
      updateSettingsRamUI(status);
    } catch (err) {
      showToast(`Помилка вивантаження: ${err.message}`, "err");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ---------- Quick Starter Cards ----------

  async function handleStarterClick(starterId) {
    if (starterId === "zsu_art11") {
      setMode("zsu");
      await sendMessage("ст. 11 СВС — загальні обов'язки військовослужбовців");
      return;
    }
    if (starterId === "zsu_sentry") {
      setMode("zsu");
      await sendMessage("Коли чатовому можна застосувати зброю?");
      return;
    }
    if (starterId === "docx_raport") {
      setMode("docs");
      openModal("docx-modal");
      return;
    }
    if (starterId === "math_calc") {
      setMode("auto");
      await sendMessage("347 + 589");
      return;
    }
    if (starterId === "exif_clean") {
      setMode("vision");
      $("file-input")?.click();
    }
  }

  // ---------- Swipe Gesture for Left Drawer (S26 Ultra Ergonomics) ----------

  function bindSwipeGestures() {
    let startX = 0;
    let startY = 0;
    let tracking = false;

    document.addEventListener("touchstart", (e) => {
      if (e.touches.length !== 1) return;
      const t = e.touches[0];
      startX = t.clientX;
      startY = t.clientY;
      const drawerOpen = $("chat-drawer")?.classList.contains("open");
      tracking = (!drawerOpen && startX <= 34) || drawerOpen;
    }, { passive: true });

    document.addEventListener("touchend", (e) => {
      if (!tracking || !e.changedTouches.length) return;
      tracking = false;
      const t = e.changedTouches[0];
      const dx = t.clientX - startX;
      const dy = Math.abs(t.clientY - startY);
      if (dy > 70) return;

      const drawerOpen = $("chat-drawer")?.classList.contains("open");
      if (!drawerOpen && startX <= 34 && dx > 60) {
        setDrawerOpen(true);
      } else if (drawerOpen && dx < -60) {
        setDrawerOpen(false);
      }
    }, { passive: true });
  }

  // ---------- Event Wiring ----------

  function bindEvents() {
    // Drawer open / close
    $("open-drawer-btn")?.addEventListener("click", () => setDrawerOpen(true));
    $("close-drawer-btn")?.addEventListener("click", () => setDrawerOpen(false));
    $("drawer-scrim")?.addEventListener("click", () => setDrawerOpen(false));

    // New chat buttons
    const onNewChat = () => createNewChat().catch((err) => showToast(`Помилка створення чату: ${err.message}`, "err"));
    $("drawer-new-chat-btn")?.addEventListener("click", onNewChat);
    $("header-new-chat-btn")?.addEventListener("click", onNewChat);
    $("popover-new-chat-btn")?.addEventListener("click", onNewChat);
    $("banner-new-chat-btn")?.addEventListener("click", onNewChat);

    // Search chats (debounced)
    let searchTimer = null;
    const searchInput = $("chat-search-input");
    const searchClear = $("chat-search-clear");
    searchInput?.addEventListener("input", () => {
      const q = searchInput.value.trim();
      state.searchQuery = q;
      searchClear?.classList.toggle("hidden", !q);
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(() => loadChats(q), 220);
    });
    searchClear?.addEventListener("click", () => {
      if (searchInput) searchInput.value = "";
      state.searchQuery = "";
      searchClear.classList.add("hidden");
      loadChats("");
    });

    // Chat list delegation (open / rename / export / delete)
    $("chat-list")?.addEventListener("click", (e) => {
      const actionBtn = e.target.closest("[data-chat-action]");
      if (actionBtn) {
        e.stopPropagation();
        const act = actionBtn.dataset.chatAction;
        const id = actionBtn.dataset.chatId;
        if (act === "delete") promptDeleteChat(id);
        else if (act === "rename") openRenameModal(id);
        else if (act === "export") openExportModal(id);
        return;
      }
      const item = e.target.closest(".chat-item");
      if (item && item.dataset.chatId) {
        openChat(item.dataset.chatId);
      }
    });

    // Drawer footer
    $("delete-all-chats-btn")?.addEventListener("click", promptDeleteAllChats);
    $("open-settings-btn")?.addEventListener("click", openSettingsModal);

    // Context pill & popover
    $("context-pill")?.addEventListener("click", () => toggleContextPopover());
    $("close-popover-btn")?.addEventListener("click", () => toggleContextPopover(false));
    $("popover-scrim")?.addEventListener("click", () => toggleContextPopover(false));
    $("popover-compact-btn")?.addEventListener("click", compactCurrentChat);
    $("banner-compact-btn")?.addEventListener("click", compactCurrentChat);

    $("dismiss-warning-btn")?.addEventListener("click", () => {
      const bucket = state.contextUsage.percent >= 90 ? "90" : "80";
      state.dismissedWarningKey = `${state.currentChatId || "none"}:${bucket}`;
      $("context-warning-banner")?.classList.add("hidden");
    });

    // Popover profile selection
    $("popover-profiles")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".profile-chip");
      if (!btn) return;
      const profile = btn.dataset.profile;
      if (profile === "custom") {
        document.querySelectorAll("#popover-profiles .profile-chip").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        $("popover-custom-row")?.classList.remove("hidden");
        $("popover-custom-input")?.focus();
      } else {
        applyContextProfile(profile);
      }
    });

    $("popover-custom-apply")?.addEventListener("click", () => {
      applyContextProfile("custom", $("popover-custom-input")?.value);
    });

    // Offline banner actions
    $("offline-retry-btn")?.addEventListener("click", () => bootstrapData());
    $("offline-settings-btn")?.addEventListener("click", openSettingsModal);

    // Quick starter cards
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => handleStarterClick(card.dataset.starter));
    });

    // Mode bar
    $("mode-bar")?.addEventListener("click", (e) => {
      const chip = e.target.closest(".mode-chip");
      if (!chip) return;
      setMode(chip.dataset.mode);
    });

    // Translate target language chips
    $("translate-options")?.addEventListener("click", (e) => {
      const chip = e.target.closest(".lang-chip");
      if (!chip) return;
      state.tgtLang = chip.dataset.lang || "uk";
      document.querySelectorAll("#translate-options .lang-chip").forEach((b) => {
        b.classList.toggle("active", b === chip);
      });
    });

    // File attach & attachment tray actions
    $("attach-btn")?.addEventListener("click", () => $("file-input")?.click());
    $("file-input")?.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleFileSelected(file);
    });
    $("remove-attachment-btn")?.addEventListener("click", () => {
      state.stagedAttachment = null;
      renderAttachmentTray();
      updateSendButtonState();
    });
    $("attachment-actions")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-tool-action]");
      if (!btn) return;
      runToolAction(btn.dataset.toolAction);
    });

    // Composer form & textarea
    const input = $("message-input");
    input?.addEventListener("input", () => {
      autoResizeTextarea();
      updateSendButtonState();
    });
    input?.addEventListener("keydown", (e) => {
      // Desktop / hardware keyboard Enter sends; Shift+Enter inserts newline
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && window.innerWidth >= 768) {
        e.preventDefault();
        sendMessage();
      }
    });
    $("composer-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    // Message list actions (Copy / Download)
    $("messages-list")?.addEventListener("click", async (e) => {
      const copyBtn = e.target.closest(".msg-copy-btn");
      if (copyBtn) {
        const idx = Number(copyBtn.dataset.msgIdx);
        const msg = state.messages[idx];
        if (msg) {
          const ok = await copyText(msg.content || "");
          if (ok) {
            const orig = copyBtn.textContent;
            copyBtn.textContent = "✓ Скопійовано";
            window.setTimeout(() => { copyBtn.textContent = orig; }, 1600);
          }
        }
        return;
      }
      const dlBtn = e.target.closest(".msg-download-btn");
      if (dlBtn) {
        triggerDownload(dlBtn.dataset.downloadUrl, dlBtn.dataset.downloadName);
      }
    });

    // Modal close buttons & backdrop click
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
    });
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) closeModal(backdrop.id);
      });
    });

    // Confirm modal OK
    $("confirm-ok-btn")?.addEventListener("click", async () => {
      const fn = state.pendingConfirmAction;
      state.pendingConfirmAction = null;
      closeModal("confirm-modal");
      if (typeof fn === "function") await fn();
    });

    // Rename modal Save
    $("rename-save-btn")?.addEventListener("click", saveRenamedChat);
    $("rename-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        saveRenamedChat();
      }
    });

    // Export modal buttons
    $("export-md-btn")?.addEventListener("click", () => runExport("md"));
    $("export-json-btn")?.addEventListener("click", () => runExport("json"));

    // DOCX Report modal submit
    $("docx-generate-btn")?.addEventListener("click", async () => {
      const title = ($("docx-doc-title")?.value || "РАПОРТ").trim();
      const recipient = ($("docx-recipient")?.value || "").trim();
      const bodyText = ($("docx-content")?.value || "").trim();
      closeModal("docx-modal");
      await runToolAction("generate_docx", {
        title,
        metadata: recipient ? { recipient } : {},
        sections: [
          ...(recipient ? [{ heading: "Адресат", text: recipient }] : []),
          { heading: title, text: bodyText || "Текст рапорту." },
        ],
      }, null);
    });

    // Video Trim modal submit
    $("trim-run-btn")?.addEventListener("click", async () => {
      const startSec = Number($("trim-start")?.value || 0);
      const endSec = Number($("trim-end")?.value || 10);
      if (!Number.isFinite(startSec) || !Number.isFinite(endSec) || endSec <= startSec) {
        showToast("Кінець має бути більшим за початок", "warn");
        return;
      }
      const attId = state.trimAttachmentId;
      closeModal("trim-modal");
      await runToolAction("video_trim", { start_sec: startSec, end_sec: endSec }, attId);
    });

    // Settings modal presets & controls
    $("preset-termux-btn")?.addEventListener("click", () => {
      $("server-url-input").value = TERMUX_DEFAULT_URL;
      $("preset-termux-btn").classList.add("active");
      $("preset-fasolka-btn").classList.remove("active");
    });

    $("preset-fasolka-btn")?.addEventListener("click", () => {
      const savedFasolka = localStorage.getItem(STORAGE_KEYS.FASOLKA_URL) || "http://100.64.0.1:8765";
      const input = $("server-url-input");
      input.value = savedFasolka;
      $("preset-fasolka-btn").classList.add("active");
      $("preset-termux-btn").classList.remove("active");
      input.focus();
      input.select();
    });

    $("ping-server-btn")?.addEventListener("click", testServerConnection);
    $("save-server-btn")?.addEventListener("click", saveServerSettings);
    $("unload-plugins-btn")?.addEventListener("click", unloadHeavyPlugins);

    $("native-settings-btn")?.addEventListener("click", () => {
      try { window.MorbLMNative?.openServerSettings?.(); } catch (_) {}
    });
    $("native-termux-btn")?.addEventListener("click", () => {
      try { window.MorbLMNative?.openTermux?.(); } catch (_) {}
    });

    $("settings-profiles")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".profile-chip");
      if (!btn) return;
      state.defaultProfile = btn.dataset.profile;
      document.querySelectorAll("#settings-profiles .profile-chip").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      $("settings-custom-row")?.classList.toggle("hidden", state.defaultProfile !== "custom");
    });

    // Escape closes popovers/modals/drawer
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        toggleContextPopover(false);
        setDrawerOpen(false);
        document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.add("hidden"));
      }
    });

    bindSwipeGestures();
  }

  // ---------- Bootstrap & Service Worker ----------

  async function bootstrapData() {
    await refreshServerStatus();
    const chats = await loadChats(state.searchQuery);
    const lastId = localStorage.getItem(STORAGE_KEYS.LAST_CHAT_ID);

    if (lastId && chats.some((c) => c.id === lastId)) {
      await openChat(lastId, { closeDrawer: false });
    } else if (chats.length > 0 && !state.currentChatId) {
      await openChat(chats[0].id, { closeDrawer: false });
    } else if (!chats.length) {
      resetToEmptyState();
    }
    updateSendButtonState();
  }

  function registerServiceWorker() {
    if ("serviceWorker" in navigator && (window.location.protocol === "https:" || window.location.protocol === "http:")) {
      navigator.serviceWorker.register("/sw.js").catch(() => {
        // Non-fatal in WebView / private mode
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    setMode("auto");
    renderContextIndicator();
    updateSendButtonState();
    registerServiceWorker();
    bootstrapData();
  });
})();
