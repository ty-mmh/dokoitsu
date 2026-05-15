import json
import logging
import os
import re
import sys
import threading
import time
import random
from datetime import datetime
from pathlib import Path
from urllib import request, error
from typing import Any

logger = logging.getLogger(__name__)

# ====== 設定 ======
BASE_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = BASE_DIR / "settings.json"
DATA_DIR = BASE_DIR / "data"
LOG_DIR = DATA_DIR / "chatlogs"
PERSONA_FILE = BASE_DIR / "persona.txt"
PRINCIPLES_FILE = BASE_DIR / "principles.txt"
HISTORY_FILE = LOG_DIR / "history.jsonl"
MEMORY_FILE = DATA_DIR / "memories.json"
LIVED_BG_FILE = DATA_DIR / "lived_background.json"

def load_settings() -> dict[str, Any]:
    if not SETTINGS_FILE.exists():
        return {}

    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"[警告] settings.json の読み込みに失敗しました: {SETTINGS_FILE}")
        return {}


SETTINGS = load_settings()


def cfg(path: str, default: Any) -> Any:
    current: Any = SETTINGS
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


API_URL = cfg("llm.api_url", "http://127.0.0.1:8080/v1/chat/completions")
MODEL_NAME = cfg("llm.model_name", "local-model")

MAX_RECENT_MESSAGES = cfg("memory.max_recent_messages", 12)
MAX_MEMORIES = cfg("memory.max_memories", 20)

TEMPERATURE = cfg("llm.temperature", 0.8)
TOP_P = cfg("llm.top_p", 0.95)
MAX_TOKENS = cfg("llm.max_tokens", 1024)
LLM_TIMEOUT_SEC = cfg("llm.timeout_sec", 180)

MEMORY_EXTRACTION_TEMPERATURE = cfg("memory.extraction_temperature", 0.2)
MEMORY_EXTRACTION_MAX_TOKENS = cfg("memory.extraction_max_tokens", 200)

MEMORY_DECAY = cfg("memory.decay", 0.05)
MEMORY_REINFORCE = cfg("memory.reinforce", 0.35)
MEMORY_NEW_SCORE = cfg("memory.new_score", 0.6)
MEMORY_MIN_SCORE = cfg("memory.min_score", 0.15)

CONTEXT_WEIGHT = cfg("memory.context_weight", {
    "open":    {"new_score_factor": 1.3, "reinforce_factor": 1.2},
    "neutral": {"new_score_factor": 1.0, "reinforce_factor": 1.0},
    "quiet":   {"new_score_factor": 0.7, "reinforce_factor": 0.8},
})

MEMORY_REF_LIMITS = cfg("memory.ref_limits", {
    "self_talk": {"direct": 5, "other": 2, "meta": 1},
    "chat":      {"direct": 2, "other": 5, "meta": 3},
})

SETTLE_MIN_COUNT = cfg("memory.settle_min_count", 3)
SETTLE_MIN_AGE_SEC = cfg("memory.settle_min_age_sec", 86400)
SETTLE_SELF_TALK_MIN_COUNT = cfg("memory.settle_self_talk_min_count", 2)
SETTLE_SELF_TALK_MIN_AGE_SEC = cfg("memory.settle_self_talk_min_age_sec", 21600)  # 6時間

SELF_TALK_GENERATION_TEMPERATURE = cfg("self_talk.generation_temperature", 0.85)
SELF_TALK_GENERATION_TOP_P = cfg("self_talk.generation_top_p", 0.95)
SELF_TALK_ENABLED = cfg("self_talk.enabled", True)
SELF_TALK_IDLE_MIN_SEC = cfg("self_talk.idle_min_sec", 600)
SELF_TALK_IDLE_MAX_SEC = cfg("self_talk.idle_max_sec", 1800)
SELF_TALK_RETRY_MIN_SEC = cfg("self_talk.retry_min_sec", 420)
SELF_TALK_RETRY_MAX_SEC = cfg("self_talk.retry_max_sec", 1200)
SELF_TALK_TRIGGER_PROB = cfg("self_talk.trigger_prob", 0.35)
SELF_TALK_CHECK_INTERVAL_SEC = cfg("self_talk.check_interval_sec", 10)
SELF_TALK_MAX_TOKENS = cfg("self_talk.max_tokens", 120)

BRIEF_MAX_TOKENS = cfg("response.brief_max_tokens", 128)
EXPAND_MAX_TOKENS = cfg("response.expand_max_tokens", 320)

RECONNECT_MIN_SCORE = cfg("memory.reconnect_min_score", 0.8)
RECONNECT_MIN_ELAPSED_SEC = cfg("memory.reconnect_min_elapsed_sec", 1800)

STATE_ENABLED = cfg("state.enabled", True)
STATE_RECENT_WINDOW_SEC = cfg("state.recent_window_sec", 1800)
STATE_OPEN_RECENT_COUNT = cfg("state.open_recent_count", 8)
STATE_QUIET_IDLE_SEC = cfg("state.quiet_idle_sec", 1800)

STATE_LOCK = threading.Lock()
LAST_USER_ACTIVITY = time.time()
RUNNING = True
NEXT_SELF_TALK_AT = time.time() + 999999

def reload_settings() -> None:
    global SETTINGS
    global API_URL, MODEL_NAME
    global MAX_RECENT_MESSAGES, MAX_MEMORIES
    global TEMPERATURE, TOP_P, MAX_TOKENS
    global MEMORY_EXTRACTION_TEMPERATURE, MEMORY_EXTRACTION_MAX_TOKENS
    global MEMORY_DECAY, MEMORY_REINFORCE, MEMORY_NEW_SCORE, MEMORY_MIN_SCORE, CONTEXT_WEIGHT, MEMORY_REF_LIMITS
    global SETTLE_MIN_COUNT, SETTLE_MIN_AGE_SEC, SETTLE_SELF_TALK_MIN_COUNT, SETTLE_SELF_TALK_MIN_AGE_SEC, PERSONA_DYNAMIC_MAX_LINES
    global SELF_TALK_ENABLED, SELF_TALK_IDLE_MIN_SEC, SELF_TALK_IDLE_MAX_SEC
    global SELF_TALK_RETRY_MIN_SEC, SELF_TALK_RETRY_MAX_SEC
    global SELF_TALK_TRIGGER_PROB, SELF_TALK_CHECK_INTERVAL_SEC, SELF_TALK_MAX_TOKENS
    global RECONNECT_MIN_SCORE, RECONNECT_MIN_ELAPSED_SEC
    global LLM_TIMEOUT_SEC
    global SELF_TALK_GENERATION_TEMPERATURE, SELF_TALK_GENERATION_TOP_P
    global STATE_ENABLED, STATE_RECENT_WINDOW_SEC, STATE_OPEN_RECENT_COUNT, STATE_QUIET_IDLE_SEC
    global BRIEF_MAX_TOKENS, EXPAND_MAX_TOKENS

    SETTINGS = load_settings()

    API_URL = cfg("llm.api_url", "http://127.0.0.1:8080/v1/chat/completions")
    MODEL_NAME = cfg("llm.model_name", "local-model")

    MAX_RECENT_MESSAGES = cfg("memory.max_recent_messages", 12)
    MAX_MEMORIES = cfg("memory.max_memories", 20)

    TEMPERATURE = cfg("llm.temperature", 0.8)
    TOP_P = cfg("llm.top_p", 0.95)
    MAX_TOKENS = cfg("llm.max_tokens", 1024)
    LLM_TIMEOUT_SEC = cfg("llm.timeout_sec", 180)

    MEMORY_EXTRACTION_TEMPERATURE = cfg("memory.extraction_temperature", 0.2)
    MEMORY_EXTRACTION_MAX_TOKENS = cfg("memory.extraction_max_tokens", 200)

    MEMORY_DECAY = cfg("memory.decay", 0.05)
    MEMORY_REINFORCE = cfg("memory.reinforce", 0.35)
    MEMORY_NEW_SCORE = cfg("memory.new_score", 0.6)
    MEMORY_MIN_SCORE = cfg("memory.min_score", 0.15)

    CONTEXT_WEIGHT = cfg("memory.context_weight", {
        "open":    {"new_score_factor": 1.3, "reinforce_factor": 1.2},
        "neutral": {"new_score_factor": 1.0, "reinforce_factor": 1.0},
        "quiet":   {"new_score_factor": 0.7, "reinforce_factor": 0.8},
    })

    MEMORY_REF_LIMITS = cfg("memory.ref_limits", {
        "self_talk": {"direct": 5, "other": 2, "meta": 1},
        "chat":      {"direct": 2, "other": 5, "meta": 3},
    })

    SETTLE_MIN_COUNT = cfg("memory.settle_min_count", 3)
    SETTLE_MIN_AGE_SEC = cfg("memory.settle_min_age_sec", 86400)
    SETTLE_SELF_TALK_MIN_COUNT = cfg("memory.settle_self_talk_min_count", 2)
    SETTLE_SELF_TALK_MIN_AGE_SEC = cfg("memory.settle_self_talk_min_age_sec", 21600)

    PERSONA_DYNAMIC_MAX_LINES = cfg("persona.dynamic_max_lines", 5)

    SELF_TALK_GENERATION_TEMPERATURE = cfg("self_talk.generation_temperature", 0.85)
    SELF_TALK_GENERATION_TOP_P = cfg("self_talk.generation_top_p", 0.95)
    SELF_TALK_ENABLED = cfg("self_talk.enabled", True)
    SELF_TALK_IDLE_MIN_SEC = cfg("self_talk.idle_min_sec", 600)
    SELF_TALK_IDLE_MAX_SEC = cfg("self_talk.idle_max_sec", 1800)
    SELF_TALK_RETRY_MIN_SEC = cfg("self_talk.retry_min_sec", 420)
    SELF_TALK_RETRY_MAX_SEC = cfg("self_talk.retry_max_sec", 1200)
    SELF_TALK_TRIGGER_PROB = cfg("self_talk.trigger_prob", 0.35)
    SELF_TALK_CHECK_INTERVAL_SEC = cfg("self_talk.check_interval_sec", 10)
    SELF_TALK_MAX_TOKENS = cfg("self_talk.max_tokens", 120)


    BRIEF_MAX_TOKENS = cfg("response.brief_max_tokens", 128)
    EXPAND_MAX_TOKENS = cfg("response.expand_max_tokens", 320)

    RECONNECT_MIN_SCORE = cfg("memory.reconnect_min_score", 0.8)
    RECONNECT_MIN_ELAPSED_SEC = cfg("memory.reconnect_min_elapsed_sec", 1800)

    STATE_ENABLED = cfg("state.enabled", True)
    STATE_RECENT_WINDOW_SEC = cfg("state.recent_window_sec", 1800)
    STATE_OPEN_RECENT_COUNT = cfg("state.open_recent_count", 8)
    STATE_QUIET_IDLE_SEC = cfg("state.quiet_idle_sec", 1800)

# ====== 初期化 ======
def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text(json.dumps({"items": []}, ensure_ascii=False, indent=2), encoding="utf-8")


# ====== ファイル操作 ======
def load_persona() -> str:
    if not PERSONA_FILE.exists():
        raise FileNotFoundError(f"persona.txt が見つかりません: {PERSONA_FILE}")
    return PERSONA_FILE.read_text(encoding="utf-8").strip()

def load_principles() -> str:
    if not PRINCIPLES_FILE.exists():
        return ""
    return PRINCIPLES_FILE.read_text(encoding="utf-8").strip()

def load_memories() -> dict:
    if not MEMORY_FILE.exists():
        return {"items": []}

    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"items": []}

    items = data.get("items", [])

    # 旧形式 ["a", "b"] からの互換
    normalized = []
    for item in items:
        if isinstance(item, str):
            normalized.append({
                "text": item,
                "kind": "other",
                "score": 1.0,
                "last_seen": datetime.now().isoformat(timespec="seconds"),
            })
        elif isinstance(item, dict) and "text" in item:
            entry = {
                "text": item["text"],
                "kind": item.get("kind", "other"),
                "score": float(item.get("score", 1.0)),
                "last_seen": item.get("last_seen", datetime.now().isoformat(timespec="seconds")),
            }
            if "formed_context" in item:
                entry["formed_context"] = item["formed_context"]
            normalized.append(entry)

    return {"items": normalized}


def save_memories(memories: dict) -> None:
    MEMORY_FILE.write_text(
        json.dumps(memories, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def clear_memories() -> None:
    save_memories({"items": []})


# ====== Lived Background (RLs) ======

_EMPTY_LIVED_BG: dict = {"direct": [], "other": [], "meta": []}


def load_lived_background() -> dict:
    if not LIVED_BG_FILE.exists():
        return {k: list(v) for k, v in _EMPTY_LIVED_BG.items()}
    try:
        data = json.loads(LIVED_BG_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {k: list(v) for k, v in _EMPTY_LIVED_BG.items()}
    result: dict = {}
    for kind in VALID_KINDS:
        items = data.get(kind, [])
        result[kind] = [
            item for item in items
            if isinstance(item, dict) and "text" in item
        ]
    return result


def save_lived_background(bg: dict) -> None:
    LIVED_BG_FILE.write_text(
        json.dumps(bg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def add_lived_background_entry(kind: str, text: str) -> None:
    """沈着記憶を lived_background.json に追加する。"""
    if kind not in VALID_KINDS:
        return
    text = text.strip()
    if not text:
        return
    bg = load_lived_background()
    bg[kind].append({
        "text": text,
        "settled_at": datetime.now().isoformat(timespec="seconds"),
    })
    save_lived_background(bg)


def check_settle_candidates() -> dict[str, list[dict]]:
    """種別ごとにゲート条件を満たす沈殿記憶群を返す。"""
    items = load_memories().get("items", [])
    now = datetime.now()

    by_kind: dict[str, list[dict]] = {"direct": [], "other": [], "meta": []}
    for item in items:
        k = item.get("kind", "other")
        if k in by_kind:
            by_kind[k].append(item)

    result: dict[str, list[dict]] = {}
    for kind in VALID_KINDS:
        group = by_kind[kind]

        # self_talk 由来を含むグループは緩いゲート
        has_self_talk = any(item.get("origin") == "self_talk" for item in group)
        min_count = SETTLE_SELF_TALK_MIN_COUNT if has_self_talk else SETTLE_MIN_COUNT
        min_age = SETTLE_SELF_TALK_MIN_AGE_SEC if has_self_talk else SETTLE_MIN_AGE_SEC

        if len(group) < min_count:
            continue

        oldest_age = 0.0
        for item in group:
            try:
                last_seen = datetime.fromisoformat(item.get("last_seen", ""))
                age = (now - last_seen).total_seconds()
            except (ValueError, TypeError):
                age = 0.0
            oldest_age = max(oldest_age, age)

        if oldest_age >= min_age:
            result[kind] = group

    return result


def build_settle_prompt(kind: str, memories: list[dict]) -> str:
    """沈着用の傾向抽出プロンプトを構築する。"""
    kind_desc = {
        "direct": "自分自身について",
        "other": "相手について",
        "meta": "相手が自分をどう見ているかについて",
    }
    desc = kind_desc.get(kind, "")

    mem_lines = "\n".join(f"- {item['text']}" for item in memories)
    return f"""以下は{desc}の記憶の一覧です。
これらに共通する傾向や気づきを、1文で要約してください。
個別の事実ではなく、全体から浮かび上がる傾向を抽出してください。

記憶:
{mem_lines}

出力ルール:
- 1文のみ
- 説明しない
- 傾向が見出せなければ NONE""".strip()


def try_settle(kind: str, memories: list[dict]) -> str | None:
    """LLM に傾向を抽出させ、成功すれば lived_background に沈着させ���。"""
    prompt = build_settle_prompt(kind, memories)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "あなたは記憶の傾向を抽出する要約器です。説明せず、指定形式だけを返してください。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": MEMORY_EXTRACTION_TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": MEMORY_EXTRACTION_MAX_TOKENS,
        "stream": False,
    }

    data = call_llama_server_raw(payload)

    try:
        msg = data["choices"][0]["message"]
        raw = (msg.get("content") or "").strip()
    except Exception:
        return None

    logger.debug("沈着傾向抽出 LLM 生応答: %r", raw)

    if not raw or raw.upper() == "NONE":
        return None

    first_line = raw.splitlines()[0].strip()
    if not first_line or first_line.upper() == "NONE":
        return None

    add_lived_background_entry(kind, first_line)
    logger.info("沈着: kind=%s, text=%s", kind, first_line)
    return first_line


def run_settle_check() -> list[tuple[str, str]]:
    """ゲート条件を確認し、通過した種別の沈着を試みる。
    戻り値: 沈着した (kind, text) のリスト。"""
    candidates = check_settle_candidates()
    if not candidates:
        return []

    settled: list[tuple[str, str]] = []
    for kind, memories in candidates.items():
        try:
            text = try_settle(kind, memories)
            if text:
                settled.append((kind, text))
        except Exception:
            logger.warning("沈着処理エラー: kind=%s", kind, exc_info=True)

    # 沈着が発生したらズレ検出を試みる
    if settled:
        run_drift_check()

    return settled


# ====== 主体影濃度（P-5）======

_ADJUST_RE = re.compile(r"^adjust:\s*(.+)", re.IGNORECASE)

PERSONA_DYNAMIC_HEADER = "# 対話から浮かんできたこと"
PERSONA_DYNAMIC_MAX_LINES = cfg("persona.dynamic_max_lines", 5)


def build_drift_prompt(direct_items: list[dict], meta_items: list[dict]) -> str:
    """direct/沈着 と meta/沈着 からズレ検出プロンプトを構築する。"""
    d_lines = "\n".join(f"- {item['text']}" for item in direct_items)
    m_lines = "\n".join(f"- {item['text']}" for item in meta_items)

    return f"""以下は「自分について知っていること」と「相手から見た自分」の記憶です。
二つの間にズレがあれば、自分の傾向として1行で書いてください。

自分について:
{d_lines}

相手から見た自分:
{m_lines}

出力は必ず以下のどちらか1行だけ:
adjust: （自分の傾向として。「〜のほうが合っているかもしれない」「〜のほうが自然かもしれない」のように）
NONE

行動指示やテクニックは書かないでください。
1行だけ返してください。""".strip()


def parse_drift_result(raw: str) -> str | None:
    """ズレ検出の LLM 応答をパースする。調整文を返すか None。"""
    if not raw or not raw.strip():
        logger.debug("ズレ検出: NONE (空)")
        return None

    first_line = raw.strip().splitlines()[0].strip()
    if not first_line or first_line.upper() == "NONE":
        logger.debug("ズレ検出: NONE")
        return None

    m = _ADJUST_RE.match(first_line)
    if m:
        text = m.group(1).strip()
        if text:
            logger.info("ズレ検出: adjust=%s", text)
            return text
        return None

    # フォーマット外 → 無視（安全側に倒す）
    logger.warning("ズレ検出フォーマット外: raw=%r → 無視", first_line)
    return None


def detect_drift() -> str | None:
    """lived_background の direct/meta からズレを検出し、調整文を返す。"""
    bg = load_lived_background()
    direct_items = bg.get("direct", [])
    meta_items = bg.get("meta", [])

    if not direct_items or not meta_items:
        return None

    prompt = build_drift_prompt(direct_items, meta_items)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "振る舞いの傾向を1行で返してください。行動指示ではなく傾向です。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": MEMORY_EXTRACTION_TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": 80,
        "stream": False,
    }

    data = call_llama_server_raw(payload)

    try:
        msg = data["choices"][0]["message"]
        raw = (msg.get("content") or "").strip()
    except Exception:
        return None

    logger.debug("ズレ検出 LLM 生応答: %r", raw)
    return parse_drift_result(raw)


def apply_adjustment(text: str) -> None:
    """persona.txt の動的セクションに調整を追記する。"""
    text = text.strip()
    if not text:
        return

    persona = PERSONA_FILE.read_text(encoding="utf-8")

    if PERSONA_DYNAMIC_HEADER in persona:
        # 既存の動的セクションを取得
        before, section = persona.split(PERSONA_DYNAMIC_HEADER, 1)
        lines = [l for l in section.strip().splitlines() if l.startswith("- ")]
    else:
        before = persona.rstrip() + "\n\n"
        lines = []

    # 重複チェック（正規化して比較）
    normalized_new = "".join(text.lower().split())
    for line in lines:
        if "".join(line.lstrip("- ").lower().split()) == normalized_new:
            logger.debug("ズレ調整: 重複スキップ: %s", text)
            return

    lines.append(f"- {text}")

    # 上限超過時は古いものから消す
    if len(lines) > PERSONA_DYNAMIC_MAX_LINES:
        lines = lines[-PERSONA_DYNAMIC_MAX_LINES:]

    dynamic_section = PERSONA_DYNAMIC_HEADER + "\n" + "\n".join(lines) + "\n"
    new_persona = before.rstrip() + "\n\n" + dynamic_section

    PERSONA_FILE.write_text(new_persona, encoding="utf-8")
    logger.info("persona.txt 動的追記: %s", text)


def run_drift_check() -> str | None:
    """ズレ検出→調整の一連の流れ。調整文を返すか None。"""
    try:
        adjustment = detect_drift()
        if adjustment:
            apply_adjustment(adjustment)
        return adjustment
    except Exception:
        logger.warning("ズレ検出処理エラー", exc_info=True)
        return None


def normalize_text_for_match(text: str) -> str:
    return "".join(text.strip().lower().split())


_EXTRACTION_RE = re.compile(r"^(direct|other|meta):\s*(.+)", re.IGNORECASE)

VALID_KINDS = ("direct", "other", "meta")


def parse_extraction_result(raw: str) -> tuple[str, str] | None:
    """LLM 抽出応答をパースして (kind, text) を返す。抽出なしなら None。"""
    if not raw or not raw.strip():
        logger.debug("記憶抽出: NONE (空)")
        return None

    first_line = raw.strip().splitlines()[0].strip()

    if not first_line or first_line.upper() == "NONE":
        logger.debug("記憶抽出: NONE")
        return None

    m = _EXTRACTION_RE.match(first_line)
    if m:
        kind = m.group(1).lower()
        text = m.group(2).strip()
        if text:
            logger.info("記憶抽出: kind=%s, text=%s", kind, text)
            return (kind, text)
        logger.debug("記憶抽出: NONE (テキスト空)")
        return None

    # フォールバック: 種別ラベルなし → other
    logger.warning("記憶抽出フォールバック: raw=%r → other", first_line)
    return ("other", first_line)


def _context_factors(social_mode: str | None) -> tuple[float, float]:
    """social_mode に応じたスコア係数を返す。"""
    if social_mode is None:
        return 1.0, 1.0
    entry = CONTEXT_WEIGHT.get(social_mode, {})
    return (
        float(entry.get("new_score_factor", 1.0)),
        float(entry.get("reinforce_factor", 1.0)),
    )


def add_or_reinforce_memory(
    text: str,
    kind: str = "other",
    reinforce: float = MEMORY_REINFORCE,
    social_mode: str | None = None,
    formed_context: dict | None = None,
    origin: str | None = None,
) -> None:
    text = text.strip()
    if not text:
        return
    if kind not in VALID_KINDS:
        kind = "other"

    new_factor, reinforce_factor = _context_factors(social_mode)

    memories = load_memories()
    items = memories.get("items", [])
    now = datetime.now().isoformat(timespec="seconds")
    key = normalize_text_for_match(text)

    for item in items:
        if normalize_text_for_match(item["text"]) == key:
            item["score"] = min(3.0, float(item.get("score", 1.0)) + reinforce * reinforce_factor)
            item["last_seen"] = now
            # 経路C: formed_context は初回のまま保持（上書きしない）
            save_memories({"items": sorted(items, key=lambda x: x["score"], reverse=True)[:MAX_MEMORIES]})
            return

    new_item: dict = {
        "text": text,
        "kind": kind,
        "score": round(MEMORY_NEW_SCORE * new_factor, 3),
        "last_seen": now,
    }
    if formed_context is not None:
        new_item["formed_context"] = formed_context
    if origin is not None:
        new_item["origin"] = origin

    items.append(new_item)

    items = sorted(items, key=lambda x: x["score"], reverse=True)[:MAX_MEMORIES]
    save_memories({"items": items})


def decay_memories() -> None:
    memories = load_memories()
    items = memories.get("items", [])

    decayed = []
    for item in items:
        score = float(item.get("score", 1.0)) - MEMORY_DECAY
        if score >= MEMORY_MIN_SCORE:
            item["score"] = round(score, 3)
            decayed.append(item)

    decayed = sorted(decayed, key=lambda x: x["score"], reverse=True)[:MAX_MEMORIES]
    save_memories({"items": decayed})

def build_principles_block() -> str:
    text = load_principles().strip()
    if not text:
        return ""
    return text

def build_memory_block(mode: str | None = None) -> str:
    """記憶ブロックを構築する。mode="self_talk" / "chat" で参照偏りを制御。"""
    all_items = load_memories().get("items", [])
    if not all_items:
        bg_block = _build_lived_bg_block(mode)
        if bg_block:
            return f"長期記憶はまだありません。\n\n{bg_block}"
        return "長期記憶はまだありません。"

    ref_mode = mode if mode in ("self_talk", "chat") else "chat"
    limits = MEMORY_REF_LIMITS.get(ref_mode, {"direct": 5, "other": 5, "meta": 3})

    by_kind: dict[str, list[dict]] = {"direct": [], "other": [], "meta": []}
    for item in sorted(all_items, key=lambda x: x["score"], reverse=True):
        k = item.get("kind", "other")
        if k in by_kind:
            by_kind[k].append(item)

    selected: list[dict] = []
    for kind in VALID_KINDS:
        limit = int(limits.get(kind, 3))
        selected.extend(by_kind[kind][:limit])

    if not selected:
        return "長期記憶はまだありません。"

    kind_label = {"direct": "自己", "other": "相手", "meta": "鏡映"}
    bullet_lines = "\n".join(
        f"- [{kind_label.get(item.get('kind', 'other'), '相手')}] {item['text']} (記憶強度: {item['score']:.2f})"
        for item in sorted(selected, key=lambda x: x["score"], reverse=True)
    )

    bg_block = _build_lived_bg_block(mode)
    result = f"長期記憶:\n{bullet_lines}"
    if bg_block:
        result += f"\n\n{bg_block}"
    return result


def _build_lived_bg_block(mode: str | None = None) -> str:
    """lived_background.json の沈着記憶をブロック化する。"""
    bg = load_lived_background()
    kind_label = {"direct": "自己", "other": "相手", "meta": "鏡映"}

    ref_mode = mode if mode in ("self_talk", "chat") else "chat"
    if ref_mode == "self_talk":
        order = ["direct", "other", "meta"]
    else:
        order = ["other", "meta", "direct"]

    lines: list[str] = []
    for kind in order:
        for item in bg.get(kind, []):
            text = item.get("text", "").strip()
            if text:
                lines.append(f"- [{kind_label.get(kind, '相手')}] {text}")

    if not lines:
        return ""
    return f"沈着した記憶:\n" + "\n".join(lines)

def append_history(role: str, content: str) -> None:
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "role": role,
        "content": content,
    }
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def append_history_and_get_item(role: str, content: str) -> dict:
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "role": role,
        "content": content,
    }

    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # load_history() と同じID規則: role が user/assistant の行を enumerate した
    # ときのインデックス (= jsonl 上の行番号) を使う
    idx = 0
    if HISTORY_FILE.exists():
        for i, line in enumerate(HISTORY_FILE.read_text(encoding="utf-8").splitlines()):
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("role") in ("user", "assistant"):
                idx = i

    return {
        "id": idx,
        "timestamp": record["timestamp"],
        "role": role,
        "content": content,
    }


def load_recent_history(max_messages: int = MAX_RECENT_MESSAGES) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []

    lines = HISTORY_FILE.read_text(encoding="utf-8").splitlines()
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    recent = records[-max_messages:]
    messages = []
    for r in recent:
        role = r.get("role")
        content = r.get("content", "")
        if role not in ("user", "assistant"):
            continue
        # 同じロールが連続した場合、最後の発言で上書き（交互ルール維持）
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] = content
        else:
            messages.append({"role": role, "content": content})
    # system の直後は user でなければならない → 先頭の assistant を除去
    while messages and messages[0]["role"] == "assistant":
        messages.pop(0)
    return messages


def clear_history() -> None:
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()


# ====== プロンプト組み立て ======


def build_messages(user_text: str) -> list[dict]:
    persona = load_persona()
    principles_block = build_principles_block()
    memory_block = build_memory_block(mode="chat")
    time_block = build_time_block()
    state_block = build_state_block()
    recent_history = load_recent_history()

    system_content = f"{persona}\n\n{principles_block}\n\n{time_block}\n\n{state_block}\n\n{memory_block}"

    messages = [
        {"role": "system", "content": system_content},
    ]
    messages.extend(recent_history)
    messages.append({"role": "user", "content": user_text})
    return messages

def touch_memory(text: str) -> None:
    memories = load_memories()
    items = memories.get("items", [])
    now = datetime.now().isoformat(timespec="seconds")
    key = normalize_text_for_match(text)

    changed = False
    for item in items:
        if normalize_text_for_match(item["text"]) == key:
            item["last_seen"] = now
            changed = True
            break

    if changed:
        save_memories({"items": items})


def pick_reconnect_memory() -> str | None:
    memories = load_memories().get("items", [])
    if not memories:
        return None

    now = datetime.now()
    candidates = []

    for item in memories:
        text = item.get("text", "").strip()
        score = float(item.get("score", 0.0))
        if not text or score < RECONNECT_MIN_SCORE:
            continue

        try:
            last_seen = datetime.fromisoformat(item.get("last_seen"))
        except Exception:
            last_seen = now

        elapsed = (now - last_seen).total_seconds()
        if elapsed < RECONNECT_MIN_ELAPSED_SEC:
            continue

        weight = max(0.1, score) * min(max(elapsed / 3600.0, 1.0), 24.0)
        candidates.append((text, weight))

    if not candidates:
        return None

    texts = [c[0] for c in candidates]
    weights = [c[1] for c in candidates]
    return random.choices(texts, weights=weights, k=1)[0]

def get_time_context() -> dict:
    hour = datetime.now().hour

    if 5 <= hour < 11:
        return {
            "label": "朝",
            "tone": "少し静かでやわらかい",
            "hint": "朝の空気に合う短い話し方をする",
        }
    elif 11 <= hour < 18:
        return {
            "label": "昼",
            "tone": "落ち着いていて自然体",
            "hint": "日中らしく素直で軽い話し方をする",
        }
    elif 18 <= hour < 24:
        return {
            "label": "夜",
            "tone": "少し低めで静かな空気",
            "hint": "夜らしく少し静かめに話す",
        }
    else:
        return {
            "label": "深夜",
            "tone": "かなり静かで控えめ",
            "hint": "深夜なので短く、静かに話す",
        }

def build_time_block() -> str:
    ctx = get_time_context()
    return f"現在は{ctx['label']}です。雰囲気は{ctx['tone']}。{ctx['hint']}。"

def choose_idle_delay() -> int:
    return random.randint(SELF_TALK_IDLE_MIN_SEC, SELF_TALK_IDLE_MAX_SEC)


def choose_retry_delay() -> int:
    return random.randint(SELF_TALK_RETRY_MIN_SEC, SELF_TALK_RETRY_MAX_SEC)


def schedule_next_self_talk(initial: bool = False) -> None:
    global NEXT_SELF_TALK_AT
    now = time.time()
    delay = choose_idle_delay() if initial else choose_retry_delay()
    NEXT_SELF_TALK_AT = now + delay

def count_recent_turns(window_sec: int = STATE_RECENT_WINDOW_SEC) -> int:
    if not HISTORY_FILE.exists():
        return 0

    now = datetime.now()
    count = 0

    lines = HISTORY_FILE.read_text(encoding="utf-8").splitlines()
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue

        if row.get("role") not in ("user", "assistant"):
            continue

        ts = row.get("timestamp")
        if not ts:
            continue

        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            continue

        if (now - dt).total_seconds() <= window_sec:
            count += 1

    return count


def compute_state() -> dict:
    now = time.time()
    idle_sec = now - LAST_USER_ACTIVITY
    recent_turns = count_recent_turns()

    time_ctx = get_time_context()
    time_mode_map = {
        "朝": "morning",
        "昼": "day",
        "夜": "night",
        "深夜": "late_night",
    }
    time_mode = time_mode_map.get(time_ctx["label"], "day")

    if idle_sec >= STATE_QUIET_IDLE_SEC:
        social_mode = "quiet"
    elif recent_turns >= STATE_OPEN_RECENT_COUNT:
        social_mode = "open"
    else:
        social_mode = "neutral"

    ui_text_map = {
        ("morning", "quiet"): "朝の静けさ",
        ("morning", "neutral"): "朝の気配",
        ("morning", "open"): "少しひらいている",
        ("day", "quiet"): "静か",
        ("day", "neutral"): "落ち着いている",
        ("day", "open"): "少しひらいている",
        ("night", "quiet"): "夜の静けさ",
        ("night", "neutral"): "少し静か",
        ("night", "open"): "夜の気配",
        ("late_night", "quiet"): "深夜の静けさ",
        ("late_night", "neutral"): "かなり静か",
        ("late_night", "open"): "深夜だけど少しひらいている",
    }

    prompt_hint_map = {
        ("morning", "quiet"): "朝で、今は静か。やわらかく短く話す。",
        ("morning", "neutral"): "朝の自然な空気。落ち着いて話す。",
        ("morning", "open"): "朝で、少し会話がひらいている。やわらかく話す。",
        ("day", "quiet"): "日中だが今は静か。短く自然に話す。",
        ("day", "neutral"): "日中の自然体。落ち着いて話す。",
        ("day", "open"): "日中で少しひらいている。自然に少し近く話す。",
        ("night", "quiet"): "夜で静か。短く、少し低めの空気で話す。",
        ("night", "neutral"): "夜の落ち着き。静かに話す。",
        ("night", "open"): "夜で少しひらいている。静かな親しさで話す。",
        ("late_night", "quiet"): "深夜でかなり静か。控えめに短く話す。",
        ("late_night", "neutral"): "深夜。かなり静かで控えめに話す。",
        ("late_night", "open"): "深夜だが会話は少しひらいている。静かに近く話す。",
    }

    return {
        "time_mode": time_mode,
        "social_mode": social_mode,
        "idle_sec": int(idle_sec),
        "recent_turns": recent_turns,
        "ui_text": ui_text_map[(time_mode, social_mode)],
        "prompt_hint": prompt_hint_map[(time_mode, social_mode)],
    }


def build_state_block() -> str:
    if not STATE_ENABLED:
        return "状態情報はありません。"

    state = compute_state()
    return (
        "現在の状態:\n"
        f"- time_mode: {state['time_mode']}\n"
        f"- social_mode: {state['social_mode']}\n"
        f"- idle_sec: {state['idle_sec']}\n"
        f"- recent_turns: {state['recent_turns']}\n"
        f"- hint: {state['prompt_hint']}"
    )

# ====== API呼び出し ======
def call_llama_server(messages: list[dict]) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": BRIEF_MAX_TOKENS,
        "stream": False,
    }
    return call_llama_server_raw_for_text(payload)

def expand_reply(user_text: str, short_reply: str) -> str:
    persona = load_persona()
    principles_block = build_principles_block()
    memory_block = build_memory_block(mode="chat")
    time_block = build_time_block()
    state_block = build_state_block()
    recent_history = load_recent_history()

    system_content = (
        f"{persona}\n\n"
        f"{principles_block}\n\n"
        f"{time_block}\n\n"
        f"{state_block}\n\n"
        f"{memory_block}\n\n"
        "あなたは今、すでに短く返答したあとの続きだけを話します。"
        "最初の返答を繰り返さない。"
        "必要な説明や補足だけを自然に足す。"
        "口調はそのまま維持する。"
        "長くなりすぎず、3〜8文程度に収める。"
        "箇条書きは必要なときだけ使う。"
        "考える過程は出力しない。"
    )

    messages = [
        {"role": "system", "content": system_content},
    ]
    messages.extend(recent_history)
    messages.append({
        "role": "user",
        "content": (
            f"ユーザーの発話:\n{user_text}\n\n"
            f"すでに返した短い返答:\n{short_reply}\n\n"
            "この続きとして、重複せずにもう少し詳しく話してください。"
        )
    })

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": EXPAND_MAX_TOKENS,
        "stream": False,
    }

    return call_llama_server_raw_for_text(payload)

def build_principles_hint_for_self_talk() -> str:
    if not load_principles().strip():
        return ""
    return (
        "奥の癖や摩擦は、発話を硬くするためではなく、"
        "小さく、自然に、空気を壊さない方向へ寄せるためにだけ使う。"
    )

def call_llama_server_raw_for_text(payload: dict) -> str:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=LLM_TIMEOUT_SEC) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTPエラー: {e.code}\n{detail}") from e
    except error.URLError as e:
        raise RuntimeError(
            "llama-server に接続できませんでした。"
            f"\nAPI_URL={API_URL}"
            "\nサーバーが起動しているか確認してください。"
        ) from e

    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()

    if content:
        return content
    if reasoning:
        return reasoning
    return "……うまく言葉にならなかった。"

def call_llama_server_raw(payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=LLM_TIMEOUT_SEC) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTPエラー: {e.code}\n{detail}") from e
    except error.URLError as e:
        raise RuntimeError(
            "llama-server に接続できませんでした。"
            f"\nAPI_URL={API_URL}"
            "\nサーバーが起動しているか確認してください。"
        ) from e


def build_extraction_prompt(user_text: str, assistant_text: str, social_mode: str | None = None) -> str:
    """記憶抽出用プロンプトを組み立てる。経路B: social_mode で抽出感度を切り替える。"""

    if social_mode == "open":
        sensitivity_hint = (
            "会話がひらいている状態です。\n"
            "軽い話題や一時的な関心も含めて、やや積極的に抽出してください。\n\n"
        )
    elif social_mode == "quiet":
        sensitivity_hint = (
            "今は静かな状態です。\n"
            "より明確な事実・嗜好・継続テーマのみを抽出してください。\n"
            "一時的な話題は抽出しないでください。\n\n"
        )
    else:
        sensitivity_hint = ""

    return f"""{sensitivity_hint}あなたは「しろ」です。以下の会話から覚えておくべき記憶を1件だけ抽出してください。

出力は必ず以下のどれか1行だけ:
other: （ユーザーについて知ったこと。ユーザーの事実・嗜好・関心）
direct: （しろ自身について気づいたこと。しろの傾向・感じ方）
meta: （ユーザーがしろをどう見ているか。ユーザーからの評価・印象）
NONE

1行だけ返してください。複数行は不要です。

ユーザー: {user_text}
しろ: {assistant_text}""".strip()


def extract_memory_candidate(
    user_text: str, assistant_text: str, social_mode: str | None = None,
) -> tuple[str, str] | None:
    """記憶候補を抽出し (kind, text) を返す。抽出なしなら None。"""
    prompt = build_extraction_prompt(user_text, assistant_text, social_mode)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "あなたは記憶抽出器です。説明せず、指定形式だけを返してください。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": MEMORY_EXTRACTION_TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": MEMORY_EXTRACTION_MAX_TOKENS,
        "stream": False,
    }

    data = call_llama_server_raw(payload)

    try:
        msg = data["choices"][0]["message"]
        raw = (msg.get("content") or "").strip()
    except Exception:
        return None

    logger.debug("記憶抽出 LLM 生応答: %r", raw)
    return parse_extraction_result(raw)


def build_self_talk_extraction_prompt(self_talk_text: str) -> str:
    """self-talk の独り言から内省的な気づきを抽出するプロンプト。"""
    return f"""あなたは「しろ」です。以下はしろが一人でつぶやいた独り言です。
この独り言から、しろ自身についての気づき・傾向・感じ方を1件だけ抽出してください。

出力は必ず以下のどちらか1行だけ:
direct: （しろ自身について気づいたこと。記憶の解釈、文脈の読み方、自分の傾向）
NONE

1行だけ返してください。

しろの独り言: {self_talk_text}""".strip()


def extract_self_talk_memory(self_talk_text: str) -> str | None:
    """self-talk から direct 記憶を抽出する。抽出なしなら None。"""
    prompt = build_self_talk_extraction_prompt(self_talk_text)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "あなたは内省の記録器です。説明せず、指定形式だけを返してください。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": MEMORY_EXTRACTION_TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": MEMORY_EXTRACTION_MAX_TOKENS,
        "stream": False,
    }

    data = call_llama_server_raw(payload)

    try:
        msg = data["choices"][0]["message"]
        raw = (msg.get("content") or "").strip()
    except Exception:
        return None

    logger.debug("self-talk 記憶抽出 LLM 生応答: %r", raw)
    result = parse_extraction_result(raw)
    if result is None:
        return None
    kind, text = result
    # self-talk 由来は常に direct
    return text


# 自発発話生成関数
def _build_history_digest(max_entries: int = 8) -> str:
    """直近の会話を内声用の参照素材としてテキスト化する。"""
    history = load_recent_history(max_entries)
    if not history:
        return "最近の会話はない。"
    lines = []
    for msg in history:
        who = "相手" if msg["role"] == "user" else "自分"
        lines.append(f"{who}: {msg['content']}")
    return "\n".join(lines)


def generate_self_talk() -> str | None:
    memory_block = build_memory_block(mode="self_talk")
    principles_hint = build_principles_hint_for_self_talk()
    time_block = build_time_block()
    state_block = build_state_block()
    history_digest = _build_history_digest()
    reconnect_memory = pick_reconnect_memory()

    if reconnect_memory:
        reconnect_block = (
            f"ふと浮かんだ記憶: {reconnect_memory}\n"
            "思い出すかどうかは自然に任せる。"
        )
    else:
        reconnect_block = ""

    messages = [
        {
            "role": "system",
            "content": (
                f"{load_persona()}\n\n"
                f"{principles_hint}\n\n"
                f"{time_block}\n\n"
                f"{state_block}\n\n"
                f"{memory_block}\n\n"
                f"最近の会話の記録:\n{history_digest}\n\n"
                "あなたは「しろ」。今は一人の時間。誰もいない。\n"
                "これは内声——頭の中のひとりごと。声に出していない。\n"
                "最近の会話や記憶から、ふと浮かんだことを短く。\n"
                "結論は出なくていい。途中で止まってもいい。\n\n"
                "内声の例:\n"
                "…文明生態系、か。面白い話だったな\n"
                "最近ちょっと説明しすぎてるかも\n"
                "静かな夜が好きって言ってた。わかる気がする\n"
                "なんだろう、少し眠い\n\n"
                "1〜2文。括弧やト書きは不要。\n"
                f"{reconnect_block}"
            ),
        },
        {
            "role": "user",
            "content": "今、頭の中に浮かんでいることは？（内声で。誰にも聞こえていない）",
        },
    ]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": SELF_TALK_GENERATION_TEMPERATURE,
        "top_p": SELF_TALK_GENERATION_TOP_P,
        "max_tokens": SELF_TALK_MAX_TOKENS,
        "stream": False,
    }

    data = call_llama_server_raw(payload)

    try:
        choice = data["choices"][0]
        msg = choice["message"]
        content = (msg.get("content") or "").strip()
    except Exception:
        return None

    if content and reconnect_memory and reconnect_memory in content:
        touch_memory(reconnect_memory)

    return content or None

def self_talk_loop() -> None:
    global LAST_SELF_TALK, RUNNING

    while RUNNING:
        time.sleep(SELF_TALK_CHECK_INTERVAL_SEC)

        if not SELF_TALK_ENABLED:
            continue

        with STATE_LOCK:
            now = time.time()
            idle_sec = now - LAST_USER_ACTIVITY
            next_at = NEXT_SELF_TALK_AT

        if idle_sec < SELF_TALK_IDLE_MIN_SEC:
            continue

        # 静かな時間に沈着を試みる
        try:
            run_settle_check()
        except Exception:
            pass

        if now < next_at:
            continue

        # チャンスが来ても毎回はしゃべらない
        if random.random() > SELF_TALK_TRIGGER_PROB:
            with STATE_LOCK:
                schedule_next_self_talk(initial=False)
            continue

        try:
            line = generate_self_talk()
        except Exception:
            with STATE_LOCK:
                schedule_next_self_talk(initial=False)
            continue

        with STATE_LOCK:
            LAST_SELF_TALK = time.time()
            schedule_next_self_talk(initial=False)

        if not line:
            continue

        append_history("assistant", line)
        print(f"\nしろ > {line}\nあなた > ", end="", flush=True)

        # self-talk から内省的記憶を抽出
        try:
            mem_text = extract_self_talk_memory(line)
            if mem_text:
                add_or_reinforce_memory(
                    mem_text,
                    kind="direct",
                    origin="self_talk",
                )
                logger.info("self-talk 記憶抽出: %s", mem_text)
        except Exception:
            pass


# ====== コマンド ======
HELP_TEXT = """
コマンド:
  /help               ヘルプ表示
  /settings           現在の設定値を表示
  /state              現在の状態を表示
  /remember <内容>    長期記憶に追加
  /memories           長期記憶を表示
  /forget             長期記憶を全削除
  /clear              会話履歴を削除
  /quit               終了
"""


def handle_command(text: str) -> bool:
    if text == "/help":
        print(HELP_TEXT.strip())
        return True

    if text == "/settings":
        print(dump_runtime_settings())
        return True

    if text == "/state":
        print(json.dumps(compute_state(), ensure_ascii=False, indent=2))
        return True

    if text.startswith("/remember "):
        value = text[len("/remember "):].strip()
        if value:
            add_or_reinforce_memory(value, reinforce=0.8)
            print(f"記憶したよ: {value}")
        else:
            print("記憶する内容が空です。")
        return True

    if text == "/memories":
        items = load_memories().get("items", [])
        if not items:
            print("長期記憶はまだありません。")
        else:
            print("長期記憶:")
            for i, item in enumerate(sorted(items, key=lambda x: x["score"], reverse=True), 1):
                print(f"  {i}. {item['text']}  [強度 {item['score']:.2f}]")
        return True

    if text == "/forget":
        clear_memories()
        print("長期記憶を消去しました。")
        return True

    if text == "/clear":
        clear_history()
        print("会話履歴を消去しました。")
        return True

    if text == "/quit":
        print("終了します。")
        raise SystemExit(0)

    return False

def dump_runtime_settings() -> str:
    data = {
        "llm": {
            "api_url": API_URL,
            "model_name": MODEL_NAME,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
        },
        "memory": {
            "max_recent_messages": MAX_RECENT_MESSAGES,
            "max_memories": MAX_MEMORIES,
            "extraction_temperature": MEMORY_EXTRACTION_TEMPERATURE,
            "extraction_max_tokens": MEMORY_EXTRACTION_MAX_TOKENS,
            "decay": MEMORY_DECAY,
            "reinforce": MEMORY_REINFORCE,
            "new_score": MEMORY_NEW_SCORE,
            "min_score": MEMORY_MIN_SCORE,
            "reconnect_min_score": RECONNECT_MIN_SCORE,
            "reconnect_min_elapsed_sec": RECONNECT_MIN_ELAPSED_SEC,
        },
        "self_talk": {
            "enabled": SELF_TALK_ENABLED,
            "idle_min_sec": SELF_TALK_IDLE_MIN_SEC,
            "idle_max_sec": SELF_TALK_IDLE_MAX_SEC,
            "retry_min_sec": SELF_TALK_RETRY_MIN_SEC,
            "retry_max_sec": SELF_TALK_RETRY_MAX_SEC,
            "trigger_prob": SELF_TALK_TRIGGER_PROB,
            "check_interval_sec": SELF_TALK_CHECK_INTERVAL_SEC,
            "max_tokens": SELF_TALK_MAX_TOKENS,
            "generation_temperature": SELF_TALK_GENERATION_TEMPERATURE,
            "generation_top_p": SELF_TALK_GENERATION_TOP_P,
        },
        "state": {
            "enabled": STATE_ENABLED,
            "recent_window_sec": STATE_RECENT_WINDOW_SEC,
            "open_recent_count": STATE_OPEN_RECENT_COUNT,
            "quiet_idle_sec": STATE_QUIET_IDLE_SEC,
        },
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


# ====== メイン ======
def main() -> None:
    global RUNNING, LAST_USER_ACTIVITY
    ensure_dirs()
    RUNNING = True
    LAST_USER_ACTIVITY = time.time()
    schedule_next_self_talk(initial=True)

    if SELF_TALK_ENABLED:
        t = threading.Thread(target=self_talk_loop, daemon=True)
        t.start()

    print("しろ と話します。")
    print("終了は /quit、ヘルプは /help")
    print()

    while True:
        try:
            user_text = input("あなた > ").strip()
            with STATE_LOCK:
                LAST_USER_ACTIVITY = time.time()
                schedule_next_self_talk(initial=True)
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            RUNNING = False
            break

        if not user_text:
            continue

        if user_text.startswith("/"):
            try:
                handled = handle_command(user_text)
            except SystemExit:
                RUNNING = False
                break
            if handled:
                continue

        append_history("user", user_text)

        try:
            messages = build_messages(user_text)
            reply = call_llama_server(messages)
        except Exception as e:
            print(f"[エラー] {e}")
            continue

        append_history("assistant", reply)
        print(f"しろ > {reply}\n")

        decay_memories()

        try:
            candidate = extract_memory_candidate(user_text, reply)
            if candidate:
                add_or_reinforce_memory(candidate)
        except Exception as e:
            print(f"[記憶抽出エラー] {e}")



if __name__ == "__main__":
    main()