"""Offline Evidence-Preserving Knowledge Base for the 4 Statutes of the Armed Forces of Ukraine.

Features:
- SQLite FTS5 (`unicode61`) full-text index for sub-10ms offline search.
- Lightweight Ukrainian suffix stemmer & inflection-tolerant query normalization.
- Military abbreviation dictionary (`СВС`, `ДС`, `СГВС`, `СС`, `ВСП`, `ЧЧ`, `ЧР`, `НШ`, `НВ`, `КВ`, `КР`, `О/С`, `КПП`, `ЗСУ`, `МОУ`, etc.).
- Integration with `memory.temporal_graph.TemporalMemoryGraph` tracking active / repealed / superseded statute lineage.
- `EvidenceValidator`-style strict grounding: every answer cites verbatim retrieved statute text and returns
  `"ABSTAIN: NOT_FOUND_IN_STATUTES"` when nothing meets the relevance threshold (0% hallucination).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from memory.atomic_memory import AtomicMemoryStore
from memory.temporal_graph import TemporalMemoryGraph
from morblm.zsu_statutes.builtin_data import (
    BUILTIN_ARTICLES,
    STATUTES_METADATA,
    BuiltinArticle,
    StatuteMetadata,
)

ABSTAIN_ANSWER = "ABSTAIN: NOT_FOUND_IN_STATUTES"

# Military abbreviations dictionary (lowercased keys -> canonical Ukrainian expansion)
MILITARY_ABBREVIATIONS: dict[str, str] = {
    "свс": "статут внутрішньої служби",
    "svs": "статут внутрішньої служби",
    "дс": "дисциплінарний статут",
    "ds": "дисциплінарний статут",
    "сгвс": "статут гарнізонної та вартової служб",
    "sgvs": "статут гарнізонної та вартової служб",
    "сс": "стройовий статут",
    "ss": "стройовий статут",
    "зсу": "збройні сили україни",
    "моу": "міністерство оборони україни",
    "всп": "військова служба правопорядку",
    "чч": "черговий військової частини",
    "пчч": "помічник чергового військової частини",
    "чр": "черговий роти",
    "др": "днювальний роти",
    "нш": "начальник штабу",
    "нв": "начальник варти",
    "пнв": "помічник начальника варти",
    "кв": "командир взводу",
    "кр": "командир роти",
    "кб": "командир батальйону",
    "кч": "командир військової частини",
    "квід": "командир відділення",
    "о/с": "особовий склад",
    "ос": "особовий склад",
    "кпп": "контрольно пропускний пункт",
    "кзз": "кімната зберігання зброї",
    "тзо": "технічні засоби охорони",
    "бп": "бойовий прапор",
    "в/ч": "військова частина",
    "вч": "військова частина",
    "дн": "добовий наряд",
    "бч": "бойове чергування",
    "гсв": "головний сержант взводу",
    "гср": "головний сержант роти",
    "вс": "воєнний стан",
}

STATUTE_CODE_ALIASES: dict[str, str] = {
    "svs": "SVS",
    "свс": "SVS",
    "548-xiv": "SVS",
    "548-14": "SVS",
    "ds": "DS",
    "дс": "DS",
    "551-xiv": "DS",
    "551-14": "DS",
    "sgvs": "SGVS",
    "сгвс": "SGVS",
    "550-xiv": "SGVS",
    "550-14": "SGVS",
    "ss": "SS",
    "сс": "SS",
    "549-xiv": "SS",
    "549-14": "SS",
}

# Phrase patterns identifying specific statutes in natural language queries
_STATUTE_PHRASE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:свс|svs|548[-–]?(?:xiv|14)|внутрішн\w*\s+служб\w*)\b", re.IGNORECASE), "SVS"),
    (re.compile(r"\b(?:дс|ds|551[-–]?(?:xiv|14)|дисциплінарн\w*\s+статут\w*)\b", re.IGNORECASE), "DS"),
    (re.compile(r"\b(?:сгвс|sgvs|550[-–]?(?:xiv|14)|гарнізонн\w*\s+(?:та\s+|і\s+)?вартов\w*)\b", re.IGNORECASE), "SGVS"),
    (re.compile(r"\b(?:сс|ss|549[-–]?(?:xiv|14)|стройов\w*\s+статут\w*)\b", re.IGNORECASE), "SS"),
]

# Ukrainian function / question words ignored during relevance coverage gating
_UK_STOPWORDS: set[str] = {
    "і", "й", "та", "а", "але", "або", "чи", "в", "у", "на", "до", "від", "з", "із", "зі",
    "за", "про", "при", "по", "для", "під", "над", "між", "без", "через", "що", "як", "коли",
    "де", "хто", "чому", "скільки", "який", "яка", "яке", "які", "яким", "яких", "якому", "яку",
    "це", "цей", "ця", "ці", "того", "цього", "його", "її", "їх", "він", "вона", "вони", "ми",
    "ви", "ти", "я", "свій", "своєї", "своїх", "свою", "свої", "є", "бути", "буде", "був", "була",
    "може", "можуть", "можна", "треба", "потрібно", "має", "мають", "повинен", "повинна", "повинні",
    "зобов'язаний", "зобовязаний", "якщо", "то", "так", "ні", "не", "же", "ж", "би", "б", "лише",
    "тільки", "також", "ще", "вже", "тут", "там", "під час", "у разі", "разі", "випадку", "випадках",
    "який", "яка", "робити", "робить", "означає", "називається", "розкажи", "поясни", "покажи", "знайди",
}

# Generic domain stems that alone should NOT satisfy relevance for unrelated queries (e.g. "рецепт борщу в ЗСУ")
_GENERIC_DOMAIN_STEMS: set[str] = {
    "статут", "статт", "ст", "зсу", "збройн", "сил", "україн", "військов", "військовослужбов",
    "служб", "арм", "закон",
}

# Ordered longest-first Ukrainian inflection suffixes for lightweight stemming
_UK_SUFFIXES: tuple[str, ...] = (
    # Verb & verbal noun suffixes
    "овуватися", "уватися", "овувати", "юватися", "иватися", "увати", "ювати", "атися", "итися", "тися",
    "овування", "ування", "ювання", "ання", "ення", "іння", "ття",
    "овують", "овуєш", "овуєм", "овуєте", "овує", "ують", "уєте", "уємо", "уєш", "ує",
    "атиме", "итиме", "ували", "овували", "ував", "увала", "ають", "яють", "аєте", "ите", "емо", "имо",
    "ати", "яти", "ити", "іти", "ути", "еш", "иш", "ить", "ать", "ять", "уть", "ють",
    # Adjective & participle suffixes
    "івського", "івському", "івським", "івських", "івської", "івською", "івський", "івська", "івське", "івські",
    "ського", "ському", "ським", "ських", "ської", "ською", "ський", "ська", "ське", "ські",
    "ового", "овому", "овим", "ових", "ової", "овою", "овий", "ова", "ове", "ові",
    "ьного", "ьному", "ьним", "ьних", "ьної", "ьною", "ьний", "ьна", "ьне", "ьні",
    "ного", "ному", "ним", "них", "ної", "ною", "ний", "на", "не", "ні",
    "ого", "ому", "ему", "ими", "іми", "ої", "ою", "ею", "єю", "их", "іх", "им", "ім", "ий", "ій",
    # Noun plural & case suffixes
    "ами", "ями", "ові", "еві", "єві", "ів", "їв", "ов", "ев", "ам", "ям", "ах", "ях", "ом", "ем", "єм",
    "ням", "нях", "ня", "ень", "ей", "ій", "ою", "ею", "єю",
    "а", "я", "о", "е", "у", "ю", "и", "і", "ї", "ь",
)

_APOSTROPHE_RE = re.compile(r"[’ʼ'`ʹ]")
_WORD_TOKEN_RE = re.compile(r"[a-zа-яіїєґ0-9]+(?:/[a-zа-яіїєґ0-9]+)?(?:[-–][a-zа-яіїєґ0-9]+)?", re.IGNORECASE)

# Direct article reference regexes
_DIRECT_ART_AFTER_RE = re.compile(
    r"(?:статт[яіюї]|ст\.?)\s*(\d+(?:[-–]\d+)?(?:\s*,\s*\d+)*)",
    re.IGNORECASE,
)


def normalize_uk_text(text: str) -> str:
    """Normalize Ukrainian apostrophes, dashes, and whitespace."""
    cleaned = _APOSTROPHE_RE.sub("'", text)
    cleaned = cleaned.replace("—", "-").replace("–", "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def ukrainian_stem(word: str) -> str:
    """Fast deterministic Ukrainian suffix stemmer for inflection-tolerant FTS5 search."""
    w = _APOSTROPHE_RE.sub("", word.lower().strip())
    if len(w) <= 3 or w.isdigit():
        return w
    for suf in _UK_SUFFIXES:
        min_root = 4 if len(suf) >= 2 else 3
        if w.endswith(suf) and len(w) - len(suf) >= min_root:
            w = w[: -len(suf)]
            break
    # Second light pass for stacked derivational/case endings on longer words
    if len(w) >= 7:
        for suf in ("енн", "анн"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[:-1]  # стягненн -> стягнен
                break
    return w


def expand_military_abbreviations(text: str) -> tuple[str, list[str]]:
    """Expand known Ukrainian military abbreviations in text; returns (expanded_text, matched_abbrevs)."""
    norm = normalize_uk_text(text)
    lower = norm.lower()
    expansions: list[str] = []
    matched: list[str] = []

    # Check slash abbreviations first (о/с, в/ч)
    for abbr in ("о/с", "в/ч"):
        if re.search(rf"(?<![a-zа-яіїєґ0-9]){re.escape(abbr)}(?![a-zа-яіїєґ0-9])", lower):
            expansions.append(MILITARY_ABBREVIATIONS[abbr])
            matched.append(abbr)

    tokens = _WORD_TOKEN_RE.findall(lower)
    for tok in tokens:
        clean_tok = _APOSTROPHE_RE.sub("", tok)
        if clean_tok in MILITARY_ABBREVIATIONS and clean_tok not in matched:
            expansions.append(MILITARY_ABBREVIATIONS[clean_tok])
            matched.append(clean_tok)

    if expansions:
        return f"{norm} {' '.join(expansions)}", matched
    return norm, matched


def normalize_for_index(text: str) -> str:
    """Create a space-separated normalized + stemmed representation for FTS5 indexing."""
    no_apos = _APOSTROPHE_RE.sub("", text.lower())
    raw_tokens = _WORD_TOKEN_RE.findall(no_apos)
    out: list[str] = []
    for tok in raw_tokens:
        out.append(tok)
        stem = ukrainian_stem(tok)
        if stem != tok:
            out.append(stem)
        if tok in MILITARY_ABBREVIATIONS:
            for exp_tok in _WORD_TOKEN_RE.findall(_APOSTROPHE_RE.sub("", MILITARY_ABBREVIATIONS[tok])):
                out.append(exp_tok)
                exp_stem = ukrainian_stem(exp_tok)
                if exp_stem != exp_tok:
                    out.append(exp_stem)
    return " ".join(out)


def resolve_statute_code(raw: str | None) -> str | None:
    """Resolve statute code or Ukrainian/English alias to canonical code: SVS | DS | SGVS | SS."""
    if not raw:
        return None
    key = normalize_uk_text(raw).lower().strip()
    if key.upper() in STATUTES_METADATA:
        return key.upper()
    if key in STATUTE_CODE_ALIASES:
        return STATUTE_CODE_ALIASES[key]
    for code, meta in STATUTES_METADATA.items():
        if key == meta.title.lower() or key in meta.aliases:
            return code
    for pat, code in _STATUTE_PHRASE_PATTERNS:
        if pat.search(key):
            return code
    return None


def _article_sort_key(article_num: str) -> float:
    """Convert article numbers like '11', '11-1', '196' into sortable float."""
    m = re.match(r"^(\d+)(?:[-–.](\d+))?", str(article_num).strip())
    if not m:
        return 999999.0
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) else 0
    return major + minor / 1000.0


def _sanitize_fts_token(token: str) -> str:
    """Keep only alphanumeric Unicode chars for safe FTS5 query syntax."""
    return re.sub(r"[^a-zа-яіїєґ0-9]", "", token.lower())


class ZSUStatutesKB:
    """Offline Evidence-Preserving Navigation Knowledge Base for the 4 ZSU Statutes."""

    def __init__(
        self,
        db_path: str | Path | None = ":memory:",
        auto_load_builtin: bool = True,
    ):
        if db_path is None:
            import os
            cand = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))) / "zsu_statutes.sqlite"
            self.db_path = str(cand) if cand.is_file() else ":memory:"
        else:
            self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        # Share SQLite connection with AtomicMemoryStore + TemporalMemoryGraph
        self.memory_store = AtomicMemoryStore(self.db_path)
        self.conn: sqlite3.Connection = self.memory_store.conn
        self.conn.row_factory = sqlite3.Row
        self.temporal_graph = TemporalMemoryGraph(self.memory_store)

        self._doc_token_cache: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
        self._init_schema()
        self._ensure_statute_metadata()
        self._sync_temporal_graph()

        if auto_load_builtin and self._article_count() == 0:
            self.load_builtin_articles()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS statutes (
                code TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                short_title TEXT NOT NULL,
                law_number TEXT NOT NULL,
                rada_doc_id TEXT NOT NULL,
                source_url TEXT NOT NULL,
                enacted_date TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                status TEXT NOT NULL,
                superseded_by TEXT,
                legal_status_warning TEXT,
                sha256 TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                statute_code TEXT NOT NULL,
                article_num TEXT NOT NULL,
                article_sort REAL NOT NULL,
                section TEXT NOT NULL,
                chapter TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                keywords TEXT NOT NULL DEFAULT '',
                normalized_title TEXT NOT NULL DEFAULT '',
                normalized_text TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'builtin',
                UNIQUE(statute_code, article_num),
                FOREIGN KEY(statute_code) REFERENCES statutes(code)
            );

            CREATE INDEX IF NOT EXISTS idx_articles_statute_num
                ON articles(statute_code, article_num);
            CREATE INDEX IF NOT EXISTS idx_articles_sort
                ON articles(statute_code, article_sort);

            CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                statute_code UNINDEXED,
                article_num,
                section,
                title,
                text,
                keywords,
                normalized_text,
                tokenize='unicode61'
            );
            """
        )
        # Backward-compatible migration if opening a DB without normalized_title
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(articles)").fetchall()}
        if "normalized_title" not in cols:
            self.conn.execute("ALTER TABLE articles ADD COLUMN normalized_title TEXT NOT NULL DEFAULT ''")
        self.conn.commit()

    def _ensure_statute_metadata(self) -> None:
        existing_rows = {
            r["code"]: dict(r)
            for r in self.conn.execute("SELECT * FROM statutes").fetchall()
        }
        now = datetime.now(timezone.utc).isoformat()
        dirty = False
        for meta in STATUTES_METADATA.values():
            cur = existing_rows.get(meta.code)
            if cur is not None and (
                cur["title"] == meta.title
                and cur["short_title"] == meta.short_title
                and cur["law_number"] == meta.law_number
                and cur["rada_doc_id"] == meta.rada_doc_id
                and cur["source_url"] == meta.source_url
                and cur["enacted_date"] == meta.enacted_date
                and cur["valid_from"] == meta.valid_from
                and cur["valid_to"] == meta.valid_to
                and cur["status"] == meta.status
                and cur["superseded_by"] == meta.superseded_by
                and cur["legal_status_warning"] == meta.legal_status_warning
            ):
                continue
            dirty = True
            self.conn.execute(
                """
                INSERT INTO statutes (
                    code, title, short_title, law_number, rada_doc_id, source_url,
                    enacted_date, valid_from, valid_to, status, superseded_by,
                    legal_status_warning, sha256, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(code) DO UPDATE SET
                    title=excluded.title,
                    short_title=excluded.short_title,
                    law_number=excluded.law_number,
                    rada_doc_id=excluded.rada_doc_id,
                    source_url=excluded.source_url,
                    enacted_date=excluded.enacted_date,
                    valid_from=excluded.valid_from,
                    valid_to=excluded.valid_to,
                    status=excluded.status,
                    superseded_by=excluded.superseded_by,
                    legal_status_warning=excluded.legal_status_warning,
                    updated_at=excluded.updated_at
                """,
                (
                    meta.code,
                    meta.title,
                    meta.short_title,
                    meta.law_number,
                    meta.rada_doc_id,
                    meta.source_url,
                    meta.enacted_date,
                    meta.valid_from,
                    meta.valid_to,
                    meta.status,
                    meta.superseded_by,
                    meta.legal_status_warning,
                    now,
                ),
            )
        if dirty:
            self.conn.commit()

    def _sync_temporal_graph(self) -> None:
        """Populate TemporalMemoryGraph with exact legal lifecycle of all 4 statutes (idempotent)."""
        for code, meta in STATUTES_METADATA.items():
            entity = f"STATUTE:{code}"
            existing = self.memory_store.get_audit_history(entity, "legal_status")
            if existing:
                continue

            if meta.status == "active":
                self.temporal_graph.record_with_conflict_check(
                    entity=entity,
                    attribute="legal_status",
                    value="active",
                    source_id=f"zakon_{meta.rada_doc_id}",
                    evidence_quote=f"{meta.law_number} «{meta.title}» — чинний.",
                    valid_from=meta.valid_from,
                    confidence=1.0,
                    supersede_existing=True,
                )
            else:
                # Record initial enactment first, then repeal/supersession at valid_to
                self.temporal_graph.record_with_conflict_check(
                    entity=entity,
                    attribute="legal_status",
                    value="active",
                    source_id=f"zakon_{meta.rada_doc_id}",
                    evidence_quote=f"{meta.law_number} «{meta.title}» — прийнятий {meta.enacted_date}.",
                    valid_from=meta.valid_from,
                    confidence=1.0,
                    supersede_existing=True,
                )
                repeal_date = meta.valid_to or "2020-03-01"
                self.temporal_graph.record_with_conflict_check(
                    entity=entity,
                    attribute="legal_status",
                    value=meta.status,
                    source_id="zakon_446_ix",
                    evidence_quote=(
                        f"{meta.law_number} втратив чинність {repeal_date}; "
                        f"замінений: {meta.superseded_by}."
                    ),
                    valid_from=repeal_date,
                    confidence=1.0,
                    supersede_existing=True,
                )
                self.temporal_graph.add_edge(
                    src=entity,
                    relation="superseded_by",
                    dst="ORDER:MOU_DRILL_REGULATION",
                    source_id="zakon_446_ix",
                    valid_from=repeal_date,
                )

    def _article_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM articles").fetchone()
        return int(row["cnt"]) if row else 0

    def load_builtin_articles(self) -> int:
        """Load curated built-in articles for all 4 ZSU statutes."""
        return self.upsert_articles(BUILTIN_ARTICLES, source_type="builtin")

    def upsert_articles(
        self,
        articles: list[BuiltinArticle | dict[str, Any]],
        source_type: str = "builtin",
        replace_statute_code: str | None = None,
    ) -> int:
        """Insert or update articles and synchronize the FTS5 index."""
        if replace_statute_code:
            code = resolve_statute_code(replace_statute_code)
            if not code:
                raise ValueError(f"Unknown statute code: {replace_statute_code}")
            old_ids = [
                r["id"]
                for r in self.conn.execute(
                    "SELECT id FROM articles WHERE statute_code=?", (code,)
                ).fetchall()
            ]
            if old_ids:
                qmarks = ",".join("?" for _ in old_ids)
                self.conn.execute(f"DELETE FROM articles_fts WHERE rowid IN ({qmarks})", old_ids)
                self.conn.execute("DELETE FROM articles WHERE statute_code=?", (code,))

        count = 0
        for item in articles:
            if isinstance(item, BuiltinArticle):
                statute_code = item.statute_code
                article_num = str(item.article_num).strip()
                section = item.section.strip()
                chapter = item.chapter.strip()
                title = item.title.strip()
                text = item.text.strip()
                keywords = item.keywords.strip()
            else:
                statute_code = resolve_statute_code(item["statute_code"]) or str(item["statute_code"]).upper()
                article_num = str(item["article_num"]).strip()
                section = str(item.get("section", "")).strip()
                chapter = str(item.get("chapter", "")).strip()
                title = str(item.get("title", "")).strip()
                text = str(item["text"]).strip()
                keywords = str(item.get("keywords", "")).strip()

            if statute_code not in STATUTES_METADATA:
                raise ValueError(f"Unsupported statute_code: {statute_code}")

            meta = STATUTES_METADATA[statute_code]
            normalized_title = normalize_for_index(f"{title} {keywords} {chapter}")
            norm_source = " ".join(
                part
                for part in (
                    meta.short_title,
                    section,
                    chapter,
                    title,
                    text,
                    keywords,
                    f"стаття {article_num}",
                )
                if part
            )
            normalized_text = normalize_for_index(norm_source)
            sort_val = _article_sort_key(article_num)

            existing = self.conn.execute(
                "SELECT id FROM articles WHERE statute_code=? AND article_num=?",
                (statute_code, article_num),
            ).fetchone()

            if existing:
                art_id = int(existing["id"])
                self.conn.execute(
                    """
                    UPDATE articles
                    SET article_sort=?, section=?, chapter=?, title=?, text=?,
                        keywords=?, normalized_title=?, normalized_text=?, source_type=?
                    WHERE id=?
                    """,
                    (
                        sort_val,
                        section,
                        chapter,
                        title,
                        text,
                        keywords,
                        normalized_title,
                        normalized_text,
                        source_type,
                        art_id,
                    ),
                )
                self.conn.execute("DELETE FROM articles_fts WHERE rowid=?", (art_id,))
            else:
                cur = self.conn.execute(
                    """
                    INSERT INTO articles (
                        statute_code, article_num, article_sort, section, chapter,
                        title, text, keywords, normalized_title, normalized_text, source_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        statute_code,
                        article_num,
                        sort_val,
                        section,
                        chapter,
                        title,
                        text,
                        keywords,
                        normalized_title,
                        normalized_text,
                        source_type,
                    ),
                )
                art_id = int(cur.lastrowid)

            self.conn.execute(
                """
                INSERT INTO articles_fts (
                    rowid, statute_code, article_num, section, title, text, keywords, normalized_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (art_id, statute_code, article_num, f"{section} {chapter}".strip(), title, text, keywords, normalized_text),
            )
            count += 1

        self.conn.commit()
        self._doc_token_cache.clear()
        return count

    def get_statute_temporal_status(
        self,
        statute_code: str,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Query TemporalMemoryGraph for a statute's legal status (current or as_of a historical date)."""
        code = resolve_statute_code(statute_code)
        if not code:
            raise ValueError(f"Unknown statute code: {statute_code}")
        entity = f"STATUTE:{code}"
        facts = self.memory_store.query(entity, "legal_status", as_of=as_of, verified_only=True)
        eff_time = as_of or "9999-12-31"
        chain = self.temporal_graph.trace_causal_chain(entity, as_of=eff_time)
        current_fact = facts[-1] if facts else None
        return {
            "statute_code": code,
            "as_of": as_of,
            "status": current_fact.value if current_fact else "unknown",
            "valid_from": current_fact.valid_from if current_fact else None,
            "valid_to": current_fact.valid_to if current_fact else None,
            "source_id": current_fact.source_id if current_fact else None,
            "evidence_quote": current_fact.evidence_quote if current_fact else None,
            "superseded_edges": [
                {
                    "src": e.src_entity,
                    "relation": e.relation,
                    "dst": e.dst_entity,
                    "valid_from": e.valid_from,
                    "source_id": e.source_id,
                }
                for e in chain
            ],
        }

    def _row_to_record(self, row: sqlite3.Row, score: float) -> dict[str, Any]:
        code = row["statute_code"]
        uk_code = {"SVS": "СВС", "DS": "ДС", "SGVS": "СГВС", "SS": "СС"}.get(code, code)
        citation = f"{uk_code}, ст. {row['article_num']} ({row['law_number']})"
        return {
            "score": round(float(score), 4),
            "statute_code": code,
            "statute_title": row["statute_title"],
            "statute_short_title": row["statute_short_title"],
            "law_number": row["law_number"],
            "legal_status": row["legal_status"],
            "superseded_by": row["superseded_by"],
            "legal_status_warning": row["legal_status_warning"],
            "section": row["section"],
            "chapter": row["chapter"],
            "article_num": row["article_num"],
            "title": row["title"],
            "text": row["text"],
            "keywords": row["keywords"],
            "source_type": row["source_type"],
            "citation": citation,
        }

    def lookup_article(self, statute_code: str, article_num: str | int) -> dict[str, Any] | None:
        """Exact lookup by statute code (or alias) and article number."""
        code = resolve_statute_code(statute_code)
        if not code:
            return None
        num_str = re.sub(r"^(?:стаття|ст\.?)\s*", "", str(article_num).strip(), flags=re.IGNORECASE)
        num_str = num_str.replace("–", "-").strip().rstrip(".")
        row = self.conn.execute(
            """
            SELECT a.*,
                   s.title AS statute_title,
                   s.short_title AS statute_short_title,
                   s.law_number AS law_number,
                   s.status AS legal_status,
                   s.superseded_by AS superseded_by,
                   s.legal_status_warning AS legal_status_warning
            FROM articles a
            JOIN statutes s ON s.code = a.statute_code
            WHERE a.statute_code = ? AND a.article_num = ?
            """,
            (code, num_str),
        ).fetchone()
        if not row:
            return None
        rec = self._row_to_record(row, score=1.0)
        rec["temporal_status"] = self.get_statute_temporal_status(code)
        return rec

    def _extract_query_terms(self, query: str) -> tuple[list[str], list[str], list[str]]:
        """Return (all_fts_terms, content_stems, specific_stems) from a query with abbreviation expansion."""
        expanded, _ = expand_military_abbreviations(query)
        no_apos = _APOSTROPHE_RE.sub("", expanded.lower())
        raw_tokens = _WORD_TOKEN_RE.findall(no_apos)

        fts_terms: list[str] = []
        content_stems: list[str] = []
        specific_stems: list[str] = []

        seen_fts: set[str] = set()
        seen_content: set[str] = set()
        seen_specific: set[str] = set()

        for tok in raw_tokens:
            clean = _sanitize_fts_token(tok)
            if not clean or len(clean) < 2:
                continue
            if clean in _UK_STOPWORDS:
                continue

            stem = ukrainian_stem(clean)
            if clean not in seen_fts:
                seen_fts.add(clean)
                fts_terms.append(clean)
            if stem and len(stem) >= 2 and stem not in seen_fts:
                seen_fts.add(stem)
                fts_terms.append(stem)

            if stem and stem not in _UK_STOPWORDS and stem not in seen_content:
                seen_content.add(stem)
                content_stems.append(stem)
                if stem not in _GENERIC_DOMAIN_STEMS and not stem.isdigit():
                    if stem not in seen_specific:
                        seen_specific.add(stem)
                        specific_stems.append(stem)

        return fts_terms, content_stems, specific_stems

    def _detect_statute_hint(self, query: str) -> str | None:
        for pat, code in _STATUTE_PHRASE_PATTERNS:
            if pat.search(query):
                return code
        return None

    def search(
        self,
        query: str,
        statute: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Inflection-tolerant SQLite FTS5 search with coverage scoring and legal status metadata."""
        if not query or not query.strip():
            return []

        statute_filter = resolve_statute_code(statute) if statute else None
        if statute and not statute_filter:
            return []

        statute_hint = statute_filter or self._detect_statute_hint(query)
        fts_terms, content_stems, specific_stems = self._extract_query_terms(query)
        if not fts_terms:
            return []

        # Build safe FTS5 OR expression with prefix matching on stems >= 4 chars for Ukrainian morphology
        fts_clauses: list[str] = []
        for term in fts_terms[:24]:
            if len(term) >= 4 and not term.isdigit():
                fts_clauses.append(f'"{term}"*')
            else:
                fts_clauses.append(f'"{term}"')
        fts_query = " OR ".join(fts_clauses)

        sql = """
            SELECT a.*,
                   s.title AS statute_title,
                   s.short_title AS statute_short_title,
                   s.law_number AS law_number,
                   s.status AS legal_status,
                   s.superseded_by AS superseded_by,
                   s.legal_status_warning AS legal_status_warning,
                   -bm25(articles_fts, 0.0, 2.0, 1.2, 4.5, 1.0, 3.5, 2.5) AS raw_bm25
            FROM articles_fts
            JOIN articles a ON a.id = articles_fts.rowid
            JOIN statutes s ON s.code = a.statute_code
            WHERE articles_fts MATCH ?
        """
        params: list[Any] = [fts_query]
        if statute_filter:
            sql += " AND a.statute_code = ?"
            params.append(statute_filter)
        sql += " ORDER BY raw_bm25 DESC LIMIT ?"
        params.append(max(top_k * 5, 20))

        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        if not rows:
            return []

        # Also identify query-only original specific stems (before abbreviation expansion noise)
        orig_no_apos = _APOSTROPHE_RE.sub("", normalize_uk_text(query).lower())
        orig_tokens = [
            _sanitize_fts_token(t)
            for t in _WORD_TOKEN_RE.findall(orig_no_apos)
            if _sanitize_fts_token(t) and _sanitize_fts_token(t) not in _UK_STOPWORDS
        ]
        orig_specific_stems: list[str] = []
        for t in orig_tokens:
            if t in MILITARY_ABBREVIATIONS:
                # Replace abbreviation by its expanded specific stems
                for et in _WORD_TOKEN_RE.findall(_APOSTROPHE_RE.sub("", MILITARY_ABBREVIATIONS[t])):
                    es = ukrainian_stem(et)
                    if es and es not in _GENERIC_DOMAIN_STEMS and es not in orig_specific_stems:
                        orig_specific_stems.append(es)
                continue
            s = ukrainian_stem(t)
            if s and len(s) >= 2 and s not in _UK_STOPWORDS and s not in _GENERIC_DOMAIN_STEMS and not s.isdigit():
                if s not in orig_specific_stems:
                    orig_specific_stems.append(s)

        ranked: list[tuple[float, dict[str, Any]]] = []
        q_norm_phrase = _APOSTROPHE_RE.sub("", normalize_uk_text(query).lower())

        for row in rows:
            art_id = int(row["id"])
            cached = self._doc_token_cache.get(art_id)
            if cached is None:
                doc_tokens = frozenset(row["normalized_text"].split())
                norm_title_str = row["normalized_title"]
                if not norm_title_str:
                    norm_title_str = normalize_for_index(f"{row['title']} {row['keywords']} {row['chapter']}")
                title_tokens = frozenset(norm_title_str.split())
                cached = (doc_tokens, title_tokens)
                self._doc_token_cache[art_id] = cached
            else:
                doc_tokens, title_tokens = cached

            def _stem_matches(stem: str, token_set: frozenset[str]) -> bool:
                if stem in token_set:
                    return True
                if len(stem) >= 4:
                    return any(dt.startswith(stem) for dt in token_set)
                return False

            # Count specific stem hits
            check_stems = orig_specific_stems or specific_stems or content_stems
            matched_specific = sum(1 for st in check_stems if _stem_matches(st, doc_tokens))
            coverage = matched_specific / len(check_stems) if check_stems else 0.0

            # Strict anti-noise gate: if the query has specific non-generic stems, require at least one match
            if orig_specific_stems and matched_specific == 0:
                continue
            if len(orig_specific_stems) >= 2 and matched_specific == 1 and coverage < 0.34:
                # Only allow 1-of-3+ hit if the single matched term is in title/keywords
                title_hits_single = sum(1 for st in orig_specific_stems if _stem_matches(st, title_tokens))
                if title_hits_single == 0:
                    continue

            title_hits = sum(1 for st in check_stems if _stem_matches(st, title_tokens))
            title_ratio = title_hits / len(check_stems) if check_stems else 0.0

            base_bm25 = max(0.0, float(row["raw_bm25"]))
            score = base_bm25 * (0.45 + 0.85 * coverage) + (3.5 * coverage) + (5.5 * title_ratio)

            # Exact phrase bonus
            if len(q_norm_phrase) >= 6 and q_norm_phrase in _APOSTROPHE_RE.sub("", row["text"].lower()):
                score += 4.0

            # Statute hint bonus when user explicitly mentioned a statute in query
            if statute_hint and row["statute_code"] == statute_hint:
                score += 2.5

            rec = self._row_to_record(row, score=score)
            rec["_coverage"] = round(coverage, 3)
            rec["_matched_terms"] = matched_specific
            rec["_query_terms"] = len(check_stems)
            ranked.append((score, rec))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in ranked[:top_k]]

    def _parse_direct_article_request(
        self,
        query: str,
        statute: str | None = None,
    ) -> tuple[str | None, list[str]] | None:
        """Detect direct article references like 'ст. 11 СВС', 'стаття 196 СГВС', 'ст 45 ДС'."""
        m = _DIRECT_ART_AFTER_RE.search(query)
        if not m:
            return None

        raw_nums = m.group(1)
        code = resolve_statute_code(statute) if statute else self._detect_statute_hint(query)

        article_nums: list[str] = []
        for part in re.split(r"\s*,\s*", raw_nums.strip()):
            part = part.replace("–", "-").strip()
            if not part:
                continue
            if "-" in part:
                # Could be a sub-article like 11-1 OR a small range like 196-198
                a_str, b_str = part.split("-", 1)
                if a_str.isdigit() and b_str.isdigit():
                    a_i, b_i = int(a_str), int(b_str)
                    if code and self.lookup_article(code, part) is not None:
                        article_nums.append(part)
                    elif a_i < b_i and (b_i - a_i) <= 10:
                        article_nums.extend(str(n) for n in range(a_i, b_i + 1))
                    else:
                        article_nums.append(part)
                else:
                    article_nums.append(part)
            else:
                article_nums.append(part)

        return (code, article_nums) if article_nums else None

    def _verify_grounding(self, records: list[dict[str, Any]]) -> bool:
        """EvidenceValidator-style grounding check: verify every cited article exists verbatim in DB."""
        if not records:
            return False
        for rec in records:
            row = self.conn.execute(
                "SELECT text FROM articles WHERE statute_code=? AND article_num=?",
                (rec["statute_code"], rec["article_num"]),
            ).fetchone()
            if row is None:
                return False
            if not rec["text"] or rec["text"] not in row["text"]:
                return False
        return True

    def answer(
        self,
        query: str,
        statute: str | None = None,
        top_k: int = 3,
        min_score: float = 2.2,
    ) -> dict[str, Any]:
        """Evidence-Preserving statute Q&A.

        Parses direct article references (e.g. `ст. 11 СВС`, `стаття 196 СГВС`, `ст 45 ДС`),
        role queries, or situational queries. Enforces strict grounding and returns
        `"ABSTAIN: NOT_FOUND_IN_STATUTES"` when nothing meets the relevance threshold.
        """
        t0 = time.perf_counter()
        if not query or not query.strip():
            return {
                "found": False,
                "status": "ABSTAIN",
                "answer": ABSTAIN_ANSWER,
                "citations": [],
                "legal_warnings": [],
                "results": [],
                "query_type": "empty",
                "grounded": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        direct = self._parse_direct_article_request(query, statute=statute)
        records: list[dict[str, Any]] = []
        query_type = "search"

        if direct is not None:
            query_type = "direct_article"
            code, art_nums = direct
            if code:
                for num in art_nums:
                    rec = self.lookup_article(code, num)
                    if rec is not None:
                        records.append(rec)
            else:
                # Bare article number without statute code: collect exact matches across statutes
                for sc in STATUTES_METADATA:
                    for num in art_nums:
                        rec = self.lookup_article(sc, num)
                        if rec is not None:
                            records.append(rec)
                records = records[:top_k]

            if not records:
                return {
                    "found": False,
                    "status": "ABSTAIN",
                    "answer": ABSTAIN_ANSWER,
                    "citations": [],
                    "legal_warnings": [],
                    "results": [],
                    "query_type": query_type,
                    "grounded": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
        else:
            candidates = self.search(query, statute=statute, top_k=top_k)
            if candidates:
                top_score = candidates[0]["score"]
                top_cov = candidates[0].get("_coverage", 0.0)
                q_terms = candidates[0].get("_query_terms", 0)
                # Strict relevance gate to eliminate hallucination on out-of-domain queries
                if top_score >= min_score and (q_terms == 0 or top_cov >= 0.45 or top_score >= 6.0):
                    records = [
                        c
                        for c in candidates
                        if c["score"] >= max(min_score, top_score * 0.45)
                    ]

        if not records or not self._verify_grounding(records):
            return {
                "found": False,
                "status": "ABSTAIN",
                "answer": ABSTAIN_ANSWER,
                "citations": [],
                "legal_warnings": [],
                "results": [],
                "query_type": query_type,
                "grounded": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        citations: list[dict[str, Any]] = []
        legal_warnings: list[str] = []
        answer_blocks: list[str] = []

        for rec in records:
            warn = rec.get("legal_status_warning")
            if warn and warn not in legal_warnings:
                legal_warnings.append(warn)
            citations.append(
                {
                    "statute_code": rec["statute_code"],
                    "statute_title": rec["statute_title"],
                    "law_number": rec["law_number"],
                    "legal_status": rec["legal_status"],
                    "article_num": rec["article_num"],
                    "section": rec["section"],
                    "chapter": rec["chapter"],
                    "title": rec["title"],
                    "citation": rec["citation"],
                }
            )
            header = f"[{rec['citation']}] {rec['title']}"
            if rec["section"]:
                header += f"\nРозділ: {rec['section']}"
                if rec["chapter"]:
                    header += f" — {rec['chapter']}"
            answer_blocks.append(f"{header}\n{rec['text']}")

        parts: list[str] = []
        if legal_warnings:
            parts.append("\n".join(legal_warnings))
        parts.extend(answer_blocks)
        formatted_answer = "\n\n".join(parts)

        # Strip internal diagnostic keys from returned results
        clean_results = [
            {k: v for k, v in rec.items() if not k.startswith("_")}
            for rec in records
        ]

        return {
            "found": True,
            "status": "OK",
            "answer": formatted_answer,
            "citations": citations,
            "legal_warnings": legal_warnings,
            "results": clean_results,
            "query_type": query_type,
            "grounded": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def list_statutes(self) -> list[dict[str, Any]]:
        """List all 4 ZSU statutes with legal status, article counts, and temporal graph lineage."""
        rows = self.conn.execute(
            """
            SELECT s.*,
                   (SELECT COUNT(*) FROM articles a WHERE a.statute_code = s.code) AS article_count
            FROM statutes s
            ORDER BY CASE s.code
                WHEN 'SVS' THEN 1
                WHEN 'DS' THEN 2
                WHEN 'SGVS' THEN 3
                WHEN 'SS' THEN 4
                ELSE 5
            END
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["temporal_status"] = self.get_statute_temporal_status(r["code"])
            out.append(item)
        return out

    def stats(self) -> dict[str, Any]:
        """Return database statistics and integrity info."""
        statutes_list = self.list_statutes()
        per_statute = {s["code"]: int(s["article_count"]) for s in statutes_list}
        tf_cnt = int(self.conn.execute("SELECT COUNT(*) FROM atomic_facts").fetchone()[0])
        te_cnt = int(self.conn.execute("SELECT COUNT(*) FROM temporal_edges").fetchone()[0])

        db_sha256: str | None = None
        if self.db_path != ":memory:" and Path(self.db_path).is_file():
            h = hashlib.sha256()
            with open(self.db_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            db_sha256 = h.hexdigest()

        return {
            "db_path": self.db_path,
            "statutes_count": len(statutes_list),
            "articles_count": sum(per_statute.values()),
            "articles_per_statute": per_statute,
            "fts5_enabled": True,
            "sqlite_version": sqlite3.sqlite_version,
            "temporal_facts_count": tf_cnt,
            "temporal_edges_count": te_cnt,
            "abbreviations_count": len(MILITARY_ABBREVIATIONS),
            "db_sha256": db_sha256,
        }
