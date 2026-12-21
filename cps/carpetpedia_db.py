"""T-042: SQLite-хранилище и импортёр данных для веб-сервиса carpets.wiki («Ковровое ДНК» v1).

Импортирует:
  - site/model/out/concepts.json (1 060 понятий и граф связей)
  - cps/pixel_schemes_bundle_v2.json (1 183 схем для чистого <path> SVG-экспорта)
  - data/gold_pool.json (549 🟢 открытых ковров) + data/showcase_30.json
  - data/schools_catalog.json (4 группы и классические школы)
  - data/sources.json (56 источников с флагами publishable / derived_publishable)

Поддерживает:
  - кросс-язычный поиск (az_key без диакритики + ru/en/az-cyrl)
  - регистрацию/логин (PBKDF2-HMAC-SHA256, роли user / editor / admin)
  - избранное и очередь премодерации UGC-правок (перевод, источник, атрибуция)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cps.az_names import az_key
from cps.provenance_check import catalog_source

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "carpetpedia_v1.sqlite"

CONCEPTS_PATH = REPO_ROOT / "site" / "model" / "out" / "concepts.json"
BUNDLE_PATH = REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"
GOLD_POOL_PATH = REPO_ROOT / "data" / "gold_pool.json"
SHOWCASE_PATH = REPO_ROOT / "data" / "showcase_30.json"
SCHOOLS_PATH = REPO_ROOT / "data" / "schools_catalog.json"
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"


def _slugify(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9_-]+", "-", s)
    return re.sub(r"-{2,}", "-", s).strip("-") or "item"


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        alg, salt, hexdigest = stored.split("$", 2)
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), hexdigest)
    except Exception:
        return False


class CarpetpediaDB:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    slug TEXT UNIQUE NOT NULL,
                    source_type TEXT NOT NULL,
                    tier INTEGER NOT NULL DEFAULT 2,
                    publishable INTEGER NOT NULL DEFAULT 0,
                    derived_publishable INTEGER NOT NULL DEFAULT 0,
                    title_json TEXT NOT NULL,
                    author TEXT DEFAULT '',
                    year INTEGER,
                    url TEXT DEFAULT '',
                    raw_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schools (
                    id TEXT PRIMARY KEY,
                    slug TEXT UNIQUE NOT NULL,
                    parent_id TEXT DEFAULT '',
                    names_json TEXT NOT NULL,
                    desc_json TEXT NOT NULL,
                    attrs_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS concepts (
                    id TEXT PRIMARY KEY,
                    slug TEXT UNIQUE NOT NULL,
                    ctype TEXT NOT NULL,
                    headword TEXT NOT NULL,
                    az_skel TEXT NOT NULL,
                    search_blob TEXT NOT NULL,
                    meaning_en TEXT DEFAULT '',
                    meaning_ru TEXT DEFAULT '',
                    names_json TEXT NOT NULL,
                    roles_json TEXT NOT NULL,
                    schools_json TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    attestations_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_concepts_skel ON concepts(az_skel);

                CREATE TABLE IF NOT EXISTS schemes (
                    id TEXT PRIMARY KEY,
                    concept_id TEXT DEFAULT '',
                    az_name TEXT DEFAULT '',
                    ru_name TEXT DEFAULT '',
                    motif TEXT DEFAULT '',
                    w INTEGER NOT NULL DEFAULT 0,
                    h INTEGER NOT NULL DEFAULT 0,
                    table_num INTEGER,
                    fig_num INTEGER,
                    source_id TEXT DEFAULT '',
                    publishable_svg INTEGER NOT NULL DEFAULT 1,
                    raw_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_schemes_concept ON schemes(concept_id);

                CREATE TABLE IF NOT EXISTS carpets (
                    id TEXT PRIMARY KEY,
                    slug TEXT UNIQUE NOT NULL,
                    origin TEXT DEFAULT '',
                    title_az TEXT NOT NULL,
                    title_en TEXT NOT NULL,
                    title_ru TEXT NOT NULL,
                    school_slug TEXT DEFAULT '',
                    date_label TEXT DEFAULT '',
                    dims TEXT DEFAULT '',
                    institution TEXT DEFAULT '',
                    inv TEXT DEFAULT '',
                    url TEXT DEFAULT '',
                    img TEXT DEFAULT '',
                    license TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'review',
                    traffic_light TEXT DEFAULT '🟢',
                    search_blob TEXT NOT NULL,
                    attrs_json TEXT NOT NULL,
                    raw_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_carpets_school ON carpets(school_slug);
                CREATE INDEX IF NOT EXISTS idx_carpets_status ON carpets(status);

                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS favorites (
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    PRIMARY KEY (user_id, entity_type, entity_id)
                );

                CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    field TEXT NOT NULL,
                    proposed_value TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewed_by INTEGER,
                    review_note TEXT DEFAULT '',
                    reviewed_at INTEGER,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_proposals_status ON proposals(status);

                CREATE TABLE IF NOT EXISTS invite_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    affiliation TEXT DEFAULT '',
                    note TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    invite_code TEXT DEFAULT '',
                    reviewed_by INTEGER,
                    reviewed_at INTEGER,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_invites_status ON invite_requests(status);
                CREATE INDEX IF NOT EXISTS idx_invites_code ON invite_requests(invite_code);
                """
            )

    def counts(self) -> Dict[str, int]:
        with self.connect() as conn:
            return {
                tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                for tbl in ("concepts", "schemes", "carpets", "schools", "sources", "users", "proposals")
            }

    def repair_catalog_refs(self) -> int:
        """Opt-in, idempotent repair of generated hypotheses in review rows only."""
        changes = 0
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            known = {row[0] for row in conn.execute("SELECT id FROM sources")}
            for row in conn.execute("SELECT id,attrs_json,url FROM carpets WHERE status='review'"):
                sid = catalog_source(row["url"])
                if not sid or sid not in known:
                    continue
                attrs = json.loads(row["attrs_json"] or "[]")
                changed = False
                for attr in attrs:
                    if (attr.get("status") == "hypothesis" and attr.get("source_url") == row["url"]
                            and attr.get("source_id") == "src:wikimedia_commons"):
                        attr["source_id"] = sid
                        changed = True
                if changed:
                    conn.execute("UPDATE carpets SET attrs_json=? WHERE id=?",
                                 (json.dumps(attrs, ensure_ascii=False), row["id"]))
                    changes += 1
        return changes

    def bootstrap_from_repo(self, force: bool = False) -> Dict[str, int]:
        """Импортировать данные из репозитория, если база пуста (или при force=True)."""
        cur = self.counts()
        if not force and cur["concepts"] > 0 and cur["carpets"] > 0:
            return cur

        with self.connect() as conn:
            if force:
                for tbl in ("concepts", "schemes", "carpets", "schools", "sources"):
                    conn.execute(f"DELETE FROM {tbl}")

            # 1. Sources
            if SOURCES_PATH.exists():
                sources_data = json.loads(SOURCES_PATH.read_text(encoding="utf-8")).get("sources") or []
                for s in sources_data:
                    sid = s["id"]
                    slug = _slugify(sid.split(":", 1)[-1])
                    conn.execute(
                        """INSERT OR REPLACE INTO sources
                        (id, slug, source_type, tier, publishable, derived_publishable, title_json, author, year, url, raw_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            sid,
                            slug,
                            s.get("source_type") or "book",
                            int(s.get("tier") or 2),
                            1 if s.get("publishable") else 0,
                            1 if s.get("derived_publishable") else 0,
                            json.dumps(s.get("title") or {}, ensure_ascii=False),
                            s.get("author") or "",
                            s.get("year"),
                            s.get("url") or "",
                            json.dumps(s, ensure_ascii=False),
                        ),
                    )

            # 2. Schools
            if SCHOOLS_PATH.exists():
                schools_data = json.loads(SCHOOLS_PATH.read_text(encoding="utf-8")).get("schools") or []
                for sc in schools_data:
                    conn.execute(
                        """INSERT OR REPLACE INTO schools
                        (id, slug, parent_id, names_json, desc_json, attrs_json)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            sc["id"],
                            sc["slug"],
                            sc.get("parent_id") or "",
                            json.dumps(sc.get("names") or {}, ensure_ascii=False),
                            json.dumps(sc.get("description") or {}, ensure_ascii=False),
                            json.dumps(sc.get("attributions") or [], ensure_ascii=False),
                        ),
                    )

            # 3. Concepts (1 060 понятий «Коврового ДНК»)
            skel_to_cid: Dict[str, str] = {}
            if CONCEPTS_PATH.exists():
                concepts = json.loads(CONCEPTS_PATH.read_text(encoding="utf-8"))
                for c in concepts:
                    cid = c["id"]
                    hw = c.get("headword") or cid
                    sk = az_key(hw)
                    names = c.get("names") or []
                    all_terms = [hw] + [n.get("v") or "" for n in names]
                    m_en = (c.get("meaning") or {}).get("en") or ""
                    m_ru = (c.get("meaning") or {}).get("ru") or ""
                    blob = " | ".join(all_terms + [m_en, m_ru, az_key(" ".join(all_terms))]).lower()
                    for n in names:
                        nv = n.get("v") or ""
                        if nv:
                            skel_to_cid.setdefault(az_key(nv), cid)
                    skel_to_cid.setdefault(sk, cid)
                    conn.execute(
                        """INSERT OR REPLACE INTO concepts
                        (id, slug, ctype, headword, az_skel, search_blob, meaning_en, meaning_ru,
                         names_json, roles_json, schools_json, sources_json, attestations_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            cid,
                            _slugify(cid),
                            c.get("type") or "ornament",
                            hw,
                            sk,
                            blob,
                            m_en,
                            m_ru,
                            json.dumps(names, ensure_ascii=False),
                            json.dumps(c.get("roles") or {}, ensure_ascii=False),
                            json.dumps(c.get("schools") or {}, ensure_ascii=False),
                            json.dumps(c.get("sources") or {}, ensure_ascii=False),
                            json.dumps(c.get("attestations") or [], ensure_ascii=False),
                        ),
                    )

            # 4. Schemes (1 183 схем из выгрузки Студии)
            if BUNDLE_PATH.exists():
                bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
                for it in bundle.get("items") or []:
                    fid = it["id"]
                    az_n = it.get("az_name") or ""
                    motif = it.get("motif") or ""
                    ru_n = it.get("name") or ""
                    cid = ""
                    for cand in (az_n, motif, ru_n):
                        if cand and az_key(cand) in skel_to_cid:
                            cid = skel_to_cid[az_key(cand)]
                            break
                    is_kerimov = bool(re.match(r"^t\d+_f\d+", fid))
                    src_id = "src:kerimov_1961_vol1" if is_kerimov else ""
                    conn.execute(
                        """INSERT OR REPLACE INTO schemes
                        (id, concept_id, az_name, ru_name, motif, w, h, table_num, fig_num, source_id, publishable_svg, raw_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            fid,
                            cid,
                            az_n,
                            ru_n,
                            motif,
                            int(it.get("w") or 0),
                            int(it.get("h") or 0),
                            it.get("table"),
                            it.get("fig"),
                            src_id,
                            1 if (is_kerimov or not src_id) else 0,
                            json.dumps(it, ensure_ascii=False),
                        ),
                    )

            # 5. Carpets (549 🟢 открытых ковров из gold_pool + витрина showcase_30)
            showcase_by_id: Dict[str, Dict[str, Any]] = {}
            if SHOWCASE_PATH.exists():
                sc_bundle = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
                for sc_c in sc_bundle.get("carpets") or []:
                    showcase_by_id[sc_c["id"]] = sc_c
                    raw_id = sc_c["id"].replace("carpet:", "").replace("-", ":", 1)
                    showcase_by_id[raw_id] = sc_c

            if GOLD_POOL_PATH.exists():
                gp = json.loads(GOLD_POOL_PATH.read_text(encoding="utf-8"))
                used_slugs: set[str] = set()
                for item in gp.get("items") or []:
                    if item.get("traffic_light") != "🟢" or not item.get("gold_eligible"):
                        continue
                    cid = f"carpet:{item['id']}"
                    sc_match = showcase_by_id.get(cid) or showcase_by_id.get(item["id"])
                    if sc_match:
                        t_az = (sc_match.get("title") or {}).get("az") or item.get("title") or item["id"]
                        t_en = (sc_match.get("title") or {}).get("en") or item.get("title") or item["id"]
                        t_ru = (sc_match.get("title") or {}).get("ru") or item.get("title") or item["id"]
                        status = sc_match.get("status") or "review"
                        attrs = sc_match.get("attributions") or []
                        base_slug = sc_match.get("slug") or _slugify(item["id"])
                    else:
                        title_raw = item.get("title") or item["id"]
                        t_az = title_raw
                        t_en = title_raw
                        t_ru = title_raw
                        status = "review"
                        attrs = []
                        source = catalog_source(item.get("url"))
                        if source:
                            attrs.append({
                                "source_id": source,
                                "author": item.get("institution") or item.get("origin") or "Museum record",
                                "confidence": "medium",
                                "status": "hypothesis",
                                "source_url": item.get("url"),
                            })
                        base_slug = _slugify(item["id"])
                    slug = base_slug
                    if slug in used_slugs:
                        h6 = hashlib.sha1(item["id"].encode("utf-8")).hexdigest()[:6]
                        slug = f"{base_slug}-{h6}"
                    used_slugs.add(slug)

                    sch_slug = _slugify(item.get("school") or "") if item.get("school") else ""
                    blob = " | ".join([
                        item["id"], t_az, t_en, t_ru, item.get("school") or "",
                        item.get("institution") or "", item.get("inv") or "",
                        az_key(t_az),
                    ]).lower()
                    conn.execute(
                        """INSERT OR REPLACE INTO carpets
                        (id, slug, origin, title_az, title_en, title_ru, school_slug, date_label,
                         dims, institution, inv, url, img, license, status, traffic_light, search_blob, attrs_json, raw_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            cid,
                            slug,
                            item.get("origin") or "",
                            t_az,
                            t_en,
                            t_ru,
                            sch_slug,
                            item.get("date") or "",
                            item.get("dims") or "",
                            item.get("institution") or "",
                            item.get("inv") or "",
                            item.get("url") or "",
                            item.get("img") or "",
                            item.get("license") or "",
                            status,
                            item.get("traffic_light") or "🟢",
                            blob,
                            json.dumps(attrs, ensure_ascii=False),
                            json.dumps(item, ensure_ascii=False),
                        ),
                    )
        return self.counts()

    # ---------- Queries ----------

    def search(self, query: str, limit: int = 30) -> Dict[str, List[Dict[str, Any]]]:
        q = (query or "").strip()
        if not q:
            return {"concepts": [], "carpets": [], "schools": []}
        q_low = q.lower()
        q_skel = az_key(q)
        like_raw = f"%{q_low}%"
        like_skel = f"%{q_skel}%" if q_skel else like_raw
        with self.connect() as conn:
            concepts = [
                dict(r)
                for r in conn.execute(
                    """SELECT id, slug, ctype, headword, meaning_en, meaning_ru, names_json, roles_json, schools_json
                       FROM concepts
                       WHERE search_blob LIKE ? OR az_skel LIKE ?
                       ORDER BY (az_skel = ?) DESC, (headword LIKE ?) DESC, headword ASC
                       LIMIT ?""",
                    (like_raw, like_skel, q_skel, f"{q_low}%", limit),
                ).fetchall()
            ]
            carpets = [
                dict(r)
                for r in conn.execute(
                    """SELECT id, slug, title_az, title_en, title_ru, school_slug, date_label, institution, img, license, status
                       FROM carpets
                       WHERE search_blob LIKE ?
                       ORDER BY (status = 'published') DESC, id ASC
                       LIMIT ?""",
                    (like_raw, limit),
                ).fetchall()
            ]
            schools = [
                dict(r)
                for r in conn.execute(
                    """SELECT id, slug, parent_id, names_json, desc_json
                       FROM schools
                       WHERE LOWER(names_json) LIKE ? OR LOWER(slug) LIKE ?
                       LIMIT ?""",
                    (like_raw, like_raw, limit),
                ).fetchall()
            ]
        return {"concepts": concepts, "carpets": carpets, "schools": schools}

    def list_concepts(self, ctype: str = "", limit: int = 60, offset: int = 0) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if ctype:
                rows = conn.execute(
                    "SELECT * FROM concepts WHERE ctype = ? ORDER BY headword ASC LIMIT ? OFFSET ?",
                    (ctype, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM concepts ORDER BY headword ASC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_concept(self, slug_or_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM concepts WHERE slug = ? OR id = ?",
                (slug_or_id, slug_or_id),
            ).fetchone()
            if not row:
                return None
            out = dict(row)
            out["schemes"] = [
                dict(s)
                for s in conn.execute(
                    "SELECT id, az_name, ru_name, motif, w, h, table_num, fig_num, publishable_svg FROM schemes WHERE concept_id = ? LIMIT 24",
                    (out["id"],),
                ).fetchall()
            ]
        return out

    def list_carpets(self, school_slug: str = "", limit: int = 48, offset: int = 0) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if school_slug:
                rows = conn.execute(
                    "SELECT * FROM carpets WHERE school_slug = ? ORDER BY (status = 'published') DESC, id ASC LIMIT ? OFFSET ?",
                    (school_slug, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM carpets ORDER BY (status = 'published') DESC, id ASC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_carpet(self, slug_or_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM carpets WHERE slug = ? OR id = ?",
                (slug_or_id, slug_or_id),
            ).fetchone()
        return dict(row) if row else None

    def list_schools(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM schools ORDER BY id ASC").fetchall()]

    def get_school(self, slug_or_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM schools WHERE slug = ? OR id = ?", (slug_or_id, slug_or_id)).fetchone()
        return dict(row) if row else None

    def list_sources(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM sources ORDER BY tier ASC, id ASC").fetchall()]

    def get_source(self, slug_or_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sources WHERE slug = ? OR id = ?", (slug_or_id, slug_or_id)).fetchone()
        return dict(row) if row else None

    def get_scheme(self, fid: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM schemes WHERE id = ?", (fid,)).fetchone()
        return dict(row) if row else None

    # ---------- Auth & Users ----------

    def create_user(self, email: str, username: str, password: str, role: str = "user") -> Dict[str, Any]:
        email = email.strip().lower()
        username = username.strip()
        if not email or "@" not in email:
            raise ValueError("Invalid email")
        if len(username) < 2:
            raise ValueError("Username too short")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters")
        if role not in ("user", "editor", "admin"):
            role = "user"
        pw_hash = _hash_password(password)
        now = int(time.time())
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (email, username, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, username, pw_hash, role, now),
            )
            uid = cur.lastrowid
        return {"id": uid, "email": email, "username": username, "role": role}

    def authenticate(self, login: str, password: str) -> Optional[Dict[str, Any]]:
        key = login.strip().lower()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = ? OR LOWER(username) = ?",
                (key, key),
            ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return None
        return {"id": row["id"], "email": row["email"], "username": row["username"], "role": row["role"]}

    def create_session(self, user_id: int, ttl_seconds: int = 86400 * 14) -> str:
        token = secrets.token_urlsafe(32)
        exp = int(time.time()) + ttl_seconds
        with self.connect() as conn:
            conn.execute("INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)", (token, user_id, exp))
        return token

    def get_session_user(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        now = int(time.time())
        with self.connect() as conn:
            row = conn.execute(
                """SELECT u.id, u.email, u.username, u.role
                   FROM sessions s JOIN users u ON s.user_id = u.id
                   WHERE s.token = ? AND s.expires_at > ?""",
                (token, now),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    # ---------- Favorites & UGC Premoderation ----------

    def toggle_favorite(self, user_id: int, entity_type: str, entity_id: str) -> bool:
        with self.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM favorites WHERE user_id = ? AND entity_type = ? AND entity_id = ?",
                (user_id, entity_type, entity_id),
            ).fetchone()
            if exists:
                conn.execute(
                    "DELETE FROM favorites WHERE user_id = ? AND entity_type = ? AND entity_id = ?",
                    (user_id, entity_type, entity_id),
                )
                return False
            conn.execute(
                "INSERT INTO favorites (user_id, entity_type, entity_id, created_at) VALUES (?, ?, ?, ?)",
                (user_id, entity_type, entity_id, int(time.time())),
            )
            return True

    def list_favorites(self, user_id: int) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT entity_type, entity_id, created_at FROM favorites WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            ]

    def create_proposal(
        self,
        user_id: int,
        entity_type: str,
        entity_id: str,
        field: str,
        proposed_value: str,
        source_ref: str,
    ) -> int:
        # T-013: правки не принимаются в премодерацию без указания источника / страницы
        if not (source_ref or "").strip():
            raise ValueError("Source reference (book+page or museum URL) is required")
        if not (proposed_value or "").strip():
            raise ValueError("Proposed value cannot be empty")
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO proposals
                (user_id, entity_type, entity_id, field, proposed_value, source_ref, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)""",
                (user_id, entity_type, entity_id, field, proposed_value.strip(), source_ref.strip(), int(time.time())),
            )
            return int(cur.lastrowid)

    def list_proposals(self, status: Optional[str] = "pending", user_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            clauses, params = [], []
            if status:
                clauses.append("p.status = ?")
                params.append(status)
            if user_id is not None:
                clauses.append("p.user_id = ?")
                params.append(user_id)
            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"""SELECT p.*, u.username AS author_name
                    FROM proposals p JOIN users u ON p.user_id = u.id
                    {where}
                    ORDER BY p.created_at DESC""",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def decide_proposal(self, proposal_id: int, reviewer_id: int, decision: str, note: str = "") -> bool:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        now = int(time.time())
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            if not row or row["status"] != "pending":
                return False
            conn.execute(
                "UPDATE proposals SET status = ?, reviewed_by = ?, review_note = ?, reviewed_at = ? WHERE id = ?",
                (decision, reviewer_id, note, now, proposal_id),
            )
            if decision == "approved":
                etype, eid, field, val = row["entity_type"], row["entity_id"], row["field"], row["proposed_value"]
                if etype == "concept":
                    if field == "meaning_en":
                        conn.execute("UPDATE concepts SET meaning_en = ? WHERE id = ?", (val, eid))
                    elif field == "meaning_ru":
                        conn.execute("UPDATE concepts SET meaning_ru = ? WHERE id = ?", (val, eid))
                elif etype == "carpet":
                    if field in ("title_az", "title_en", "title_ru"):
                        conn.execute(f"UPDATE carpets SET {field} = ? WHERE id = ?", (val, eid))
                    elif field == "publish":
                        conn.execute("UPDATE carpets SET status = 'published' WHERE id = ?", (eid,))
        return True

    # ---------- School Normalization & Cross-Entity Links ----------

    _SCHOOL_ALIASES: Dict[str, str] = {
        "karabakh": "qarabag",
        "qarabag": "qarabag",
        "baku": "baki",
        "baki": "baki",
        "ganja-gazakh": "gence_qazax",
        "ganja_gazakh": "gence_qazax",
        "gence_qazax": "gence_qazax",
        "guba-shirvan": "quba_sirvan",
        "guba_shirvan": "quba_sirvan",
        "kuba-shirvan": "quba_sirvan",
        "quba_sirvan": "quba_sirvan",
        "tabriz": "tebriz",
        "tebriz": "tebriz",
        "shirvan": "sirvan",
        "sirvan": "sirvan",
        "guba": "quba",
        "quba": "quba",
        "ganja": "gence",
        "gence": "gence",
        "gazakh": "qazax",
        "qazax": "qazax",
    }

    @classmethod
    def normalize_school_slug(cls, raw: str) -> str:
        k = (raw or "").strip().lower().replace("school:", "")
        return cls._SCHOOL_ALIASES.get(k, k)

    def _school_variants(self, slug: str) -> List[str]:
        canon = self.normalize_school_slug(slug)
        variants = {canon}
        for alias, target in self._SCHOOL_ALIASES.items():
            if target == canon:
                variants.add(alias)
        with self.connect() as conn:
            children = conn.execute(
                "SELECT slug FROM schools WHERE parent_id = ? OR parent_id = ?",
                (canon, f"school:{canon}"),
            ).fetchall()
            for ch in children:
                cs = ch["slug"]
                variants.add(cs)
                for alias, target in self._SCHOOL_ALIASES.items():
                    if target == cs:
                        variants.add(alias)
        return sorted(variants)

    def list_carpets_for_school(self, school_slug: str, limit: int = 48) -> List[Dict[str, Any]]:
        variants = self._school_variants(school_slug)
        if not variants:
            return []
        placeholders = ",".join("?" for _ in variants)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM carpets WHERE LOWER(school_slug) IN ({placeholders}) ORDER BY (status = 'published') DESC, id ASC LIMIT ?",
                (*variants, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_concepts_for_school(self, school_slug: str, limit: int = 60) -> List[Dict[str, Any]]:
        variants = self._school_variants(school_slug)
        if not variants:
            return []
        with self.connect() as conn:
            clauses = " OR ".join("LOWER(schools_json) LIKE ?" for _ in variants)
            params = [f'%"{v}"%' for v in variants] + [limit]
            rows = conn.execute(
                f"SELECT * FROM concepts WHERE {clauses} ORDER BY headword ASC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def list_related_carpets_for_concept(self, concept: Dict[str, Any], limit: int = 12) -> List[Dict[str, Any]]:
        hw = (concept.get("headword") or "").strip().lower()
        skel = (concept.get("az_skel") or "").strip().lower()
        schools = list((json.loads(concept.get("schools_json") or "{}")).keys())
        found: Dict[str, Dict[str, Any]] = {}
        with self.connect() as conn:
            if hw and len(hw) >= 3:
                for r in conn.execute(
                    "SELECT * FROM carpets WHERE search_blob LIKE ? OR search_blob LIKE ? ORDER BY (status = 'published') DESC LIMIT ?",
                    (f"%{hw}%", f"%{skel}%" if skel else f"%{hw}%", limit),
                ).fetchall():
                    found[r["id"]] = dict(r)
            if len(found) < limit and schools:
                variants: List[str] = []
                for sc in schools:
                    variants.extend(self._school_variants(sc))
                variants = sorted(set(variants))
                if variants:
                    ph = ",".join("?" for _ in variants)
                    for r in conn.execute(
                        f"SELECT * FROM carpets WHERE LOWER(school_slug) IN ({ph}) ORDER BY (status = 'published') DESC LIMIT ?",
                        (*variants, limit),
                    ).fetchall():
                        found.setdefault(r["id"], dict(r))
        return list(found.values())[:limit]

    def list_related_concepts_for_carpet(self, carpet: Dict[str, Any], limit: int = 16) -> List[Dict[str, Any]]:
        title_blob = " ".join([
            carpet.get("title_az") or "",
            carpet.get("title_en") or "",
            carpet.get("title_ru") or "",
            carpet.get("origin") or "",
        ]).lower()
        found: Dict[str, Dict[str, Any]] = {}
        tokens = [t for t in re.findall(r"[a-zəğıöüşç]{4,}", title_blob) if t not in {"carpet", "xalca", "xalçası", "rug", "wool", "cotton", "pile", "century", "with", "from", "museum"}]
        with self.connect() as conn:
            for tok in tokens[:5]:
                for r in conn.execute(
                    "SELECT id, slug, ctype, headword, meaning_en, meaning_ru FROM concepts WHERE LOWER(headword) = ? OR az_skel = ? LIMIT 4",
                    (tok, az_key(tok)),
                ).fetchall():
                    found.setdefault(r["id"], dict(r))
            sc = carpet.get("school_slug") or ""
            if sc and len(found) < limit:
                for c in self.list_concepts_for_school(sc, limit=limit):
                    found.setdefault(c["id"], c)
        return list(found.values())[:limit]

    def get_source_links(self, source_id: str, limit: int = 24) -> Dict[str, List[Dict[str, Any]]]:
        with self.connect() as conn:
            concepts = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, slug, ctype, headword, meaning_en, meaning_ru FROM concepts WHERE sources_json LIKE ? OR attestations_json LIKE ? ORDER BY headword ASC LIMIT ?",
                    (f'%"{source_id}"%', f'%"{source_id}"%', limit),
                ).fetchall()
            ]
            carpets = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, slug, title_az, title_en, title_ru, img, institution, date_label FROM carpets WHERE attrs_json LIKE ? LIMIT ?",
                    (f'%"{source_id}"%', limit),
                ).fetchall()
            ]
            schemes = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, az_name, ru_name, w, h, publishable_svg FROM schemes WHERE source_id = ? AND publishable_svg = 1 LIMIT ?",
                    (source_id, limit),
                ).fetchall()
            ]
        return {"concepts": concepts, "carpets": carpets, "schemes": schemes}

    def get_school_counts(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for sc in self.list_schools():
            slug = sc["slug"]
            out[slug] = {
                "carpets": len(self.list_carpets_for_school(slug, limit=1000)),
                "concepts": len(self.list_concepts_for_school(slug, limit=2000)),
            }
        return out

    # ---------- Invite Requests & Admin Bootstrap ----------

    def ensure_admin_user(self, username: str, password: str, email: str = "admin@carpets.wiki") -> None:
        if not username or not password:
            return
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM users WHERE LOWER(username) = ? OR LOWER(email) = ?",
                (username.strip().lower(), email.strip().lower()),
            ).fetchone()
        if not row:
            self.create_user(email=email, username=username, password=password, role="admin")

    def create_invite_request(self, name: str, email: str, affiliation: str = "", note: str = "") -> int:
        name = (name or "").strip()
        email = (email or "").strip().lower()
        if len(name) < 2:
            raise ValueError("Name is required")
        if not email or "@" not in email:
            raise ValueError("Valid email is required")
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO invite_requests (name, email, affiliation, note, status, created_at)
                   VALUES (?, ?, ?, ?, 'pending', ?)""",
                (name, email, (affiliation or "").strip(), (note or "").strip(), int(time.time())),
            )
            return int(cur.lastrowid)

    def list_invite_requests(self, status: Optional[str] = "pending") -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM invite_requests WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM invite_requests ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def decide_invite_request(self, invite_id: int, reviewer_id: int, decision: str) -> Optional[str]:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        code = f"CP-{secrets.token_hex(3).upper()}" if decision == "approved" else ""
        now = int(time.time())
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM invite_requests WHERE id = ?", (invite_id,)).fetchone()
            if not row or row["status"] != "pending":
                return None
            conn.execute(
                "UPDATE invite_requests SET status = ?, invite_code = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ?",
                (decision, code, reviewer_id, now, invite_id),
            )
        return code

    def verify_invite_code(self, code: str) -> bool:
        c = (code or "").strip().upper()
        if not c:
            return False
        env_code = (os.environ.get("CARPETPEDIA_INVITE_CODE") or "").strip().upper()
        if env_code and hmac.compare_digest(c, env_code):
            return True
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM invite_requests WHERE UPPER(invite_code) = ? AND status = 'approved'",
                (c,),
            ).fetchone()
        return row is not None
