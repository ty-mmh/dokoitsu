import json
import os
import sys
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import parse, request
from urllib.parse import urlparse
from typing import Any

import chat as core

BASE_DIR = Path(__file__).resolve().parent

HOST = "127.0.0.1"
PORT = 7860
MAX_HISTORY = 200
POLL_INTERVAL_MS = 3000

ENABLE_TTS = True
AIVIS_BASE = "http://127.0.0.1:10101"
AIVIS_STYLE_ID = 1920374592
AIVIS_TIMEOUT_SEC = 180

TTS_BASE_SPEED = 0.98
TTS_BASE_VOLUME = 0.98
TTS_BASE_PITCH = 0.0
TTS_BASE_INTONATION = 1.0
TTS_MIN_CHUNK_CHARS = 40

AVATAR_FILES: list[Path] = []
AVATAR_PATH: Path | None = None

MODEL_LOCK = threading.Lock()
TTS_LOCK = threading.Lock()

def reload_web_settings() -> None:
    global HOST, PORT, MAX_HISTORY, POLL_INTERVAL_MS
    global ENABLE_TTS, AIVIS_BASE, AIVIS_STYLE_ID, AIVIS_TIMEOUT_SEC
    global AVATAR_FILES, AVATAR_PATH
    global TTS_BASE_SPEED, TTS_BASE_VOLUME, TTS_BASE_PITCH, TTS_BASE_INTONATION
    global TTS_MIN_CHUNK_CHARS

    core.reload_settings()

    HOST = core.cfg("server.host", "127.0.0.1")
    PORT = int(core.cfg("server.port", 7860))
    MAX_HISTORY = int(core.cfg("server.max_history", 200))
    POLL_INTERVAL_MS = int(core.cfg("server.poll_interval_ms", 3000))

    ENABLE_TTS = bool(core.cfg("tts.enabled", True))
    AIVIS_BASE = str(core.cfg("tts.base_url", "http://127.0.0.1:10101"))
    AIVIS_STYLE_ID = int(core.cfg("tts.style_id", 1920374592))
    AIVIS_TIMEOUT_SEC = int(core.cfg("tts.timeout_sec", 180))
    TTS_BASE_SPEED = core.cfg("tts.base_speed", 0.98)
    TTS_BASE_VOLUME = core.cfg("tts.base_volume", 0.98)
    TTS_BASE_PITCH = core.cfg("tts.base_pitch", 0.0)
    TTS_BASE_INTONATION = core.cfg("tts.base_intonation", 1.0)
    TTS_MIN_CHUNK_CHARS = int(core.cfg("tts.min_chunk_chars", 40))

    avatar_names = core.cfg(
        "ui.avatar_candidates",
        ["avatar.png", "avatar.jpg", "avatar.jpeg", "avatar.webp"],
    )
    AVATAR_FILES = [BASE_DIR / name for name in avatar_names]
    AVATAR_PATH = get_avatar_path()

def get_character_name() -> str:
    try:
        persona = core.load_persona()
    except Exception:
        return "しろ"
    m = re.search(r"名前は[『「]([^』」]+)[』」]", persona)
    return m.group(1) if m else "しろ"


CHARACTER_NAME = get_character_name()


# fixed_build_memory_block は chat.py 側の build_memory_block が
# 三種別・参照モード対応になったため不要。モンキーパッチを削除。


def ensure_runtime() -> None:
    core.ensure_dirs()
    core.RUNNING = True
    with core.STATE_LOCK:
        core.LAST_USER_ACTIVITY = time.time()
        core.schedule_next_self_talk(initial=True)


def load_history(limit: int = MAX_HISTORY) -> list[dict]:
    if not core.HISTORY_FILE.exists():
        return []

    lines = core.HISTORY_FILE.read_text(encoding="utf-8").splitlines()
    items = []
    for idx, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        role = row.get("role")
        if role not in ("user", "assistant"):
            continue
        items.append(
            {
                "id": idx,
                "timestamp": row.get("timestamp", ""),
                "role": role,
                "content": row.get("content", ""),
            }
        )
    return items[-limit:]


def load_memories_for_ui(limit: int = 8) -> list[dict]:
    items = core.load_memories().get("items", [])
    items = sorted(items, key=lambda x: x.get("score", 0.0), reverse=True)[:limit]
    return [
        {
            "text": item.get("text", ""),
            "score": round(float(item.get("score", 0.0)), 2),
        }
        for item in items
    ]


def get_avatar_path() -> Path | None:
    for path in AVATAR_FILES:
        if path.exists():
            return path
    return None

def send_message(text: str) -> dict:
    text = text.strip()
    if not text:
        return {}

    total_start = time.perf_counter()

    with core.STATE_LOCK:
        core.LAST_USER_ACTIVITY = time.time()
        core.schedule_next_self_talk(initial=True)

    state = core.compute_state()

    llm_start = time.perf_counter()
    with MODEL_LOCK:
        messages = core.build_messages(text)
        reply = core.call_llama_server(messages)

        user_item = core.append_history_and_get_item("user", text)

        assistant_item = core.append_history_and_get_item("assistant", reply)

        core.decay_memories()

        try:
            result = core.extract_memory_candidate(
                text, reply,
                social_mode=state["social_mode"],
            )
            if result:
                kind, mem_text = result
                core.add_or_reinforce_memory(
                    mem_text,
                    kind=kind,
                    social_mode=state["social_mode"],
                    formed_context={
                        "social_mode": state["social_mode"],
                        "time_mode": state["time_mode"],
                    },
                )
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[MEMORY] 記憶抽出エラー: {e}")

        # 会話中の沈着チェック（ゲート条件でほとんどスキップされる）
        try:
            core.run_settle_check()
        except Exception:
            pass

    llm_elapsed = time.perf_counter() - llm_start
    total_elapsed = time.perf_counter() - total_start
    print(f"[TIMING] send_message total={total_elapsed:.2f}s llm={llm_elapsed:.2f}s chars={len(reply)}")

    return {
        "user_message": user_item,
        "assistant_message": assistant_item,
    }

def get_tts_params_from_state() -> dict:
    state = core.compute_state() if hasattr(core, "compute_state") else {}
    time_mode = state.get("time_mode", "day")
    social_mode = state.get("social_mode", "neutral")

    speed = TTS_BASE_SPEED
    volume = TTS_BASE_VOLUME
    pitch = TTS_BASE_PITCH
    intonation = TTS_BASE_INTONATION

    if social_mode == "quiet":
        speed -= 0.02
        volume -= 0.03
    elif social_mode == "open":
        speed += 0.01
        volume += 0.01

    if time_mode == "late_night":
        speed -= 0.01
        volume -= 0.02
    elif time_mode == "night":
        volume -= 0.01
    elif time_mode == "morning":
        volume += 0.01

    speed = max(0.92, min(1.05, speed))
    volume = max(0.90, min(1.03, volume))

    return {
        "speedScale": round(speed, 3),
        "volumeScale": round(volume, 3),
        "pitchScale": round(pitch, 3),
        "intonationScale": round(intonation, 3),
    }

def synthesize_tts(text: str) -> bytes:
    text = normalize_tts_text(text)
    if not ENABLE_TTS:
        raise RuntimeError("TTS disabled")

    text = text.strip()
    if not text:
        raise RuntimeError("empty text")

    total_start = time.perf_counter()

    query_url = f"{AIVIS_BASE}/audio_query?speaker={AIVIS_STYLE_ID}&text={parse.quote(text)}"
    query_req = request.Request(query_url, method="POST")

    with TTS_LOCK:
        q_start = time.perf_counter()
        with request.urlopen(query_req, timeout=AIVIS_TIMEOUT_SEC) as resp:
            audio_query = json.loads(resp.read().decode("utf-8"))
        q_elapsed = time.perf_counter() - q_start

        tts_params = get_tts_params_from_state()
        audio_query["speedScale"] = tts_params["speedScale"]
        audio_query["volumeScale"] = tts_params["volumeScale"]
        audio_query["pitchScale"] = tts_params["pitchScale"]
        audio_query["intonationScale"] = tts_params["intonationScale"]

        s_start = time.perf_counter()
        body = json.dumps(audio_query).encode("utf-8")
        synth_req = request.Request(
            f"{AIVIS_BASE}/synthesis?speaker={AIVIS_STYLE_ID}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(synth_req, timeout=AIVIS_TIMEOUT_SEC) as resp:
            wav = resp.read()
        s_elapsed = time.perf_counter() - s_start

    total_elapsed = time.perf_counter() - total_start
    print(
        f"[TIMING] tts total={total_elapsed:.2f}s "
        f"audio_query={q_elapsed:.2f}s synthesis={s_elapsed:.2f}s "
        f"text_len={len(text)} wav_kb={len(wav)/1024:.1f}"
    )

    return wav

def normalize_tts_text(text: str) -> str:
    text = text.strip()

    # 改行を軽くつなぐ
    text = re.sub(r"\n+", "、", text)

    # 省略記号の連打を抑える
    text = re.sub(r"\.{3,}", "……", text)

    # 句読点の重複を抑える
    text = re.sub(r"[、]{2,}", "、", text)
    text = re.sub(r"[。]{2,}", "。", text)

    # 空白を整理
    text = re.sub(r"\s+", " ", text).strip()

    return text

def self_talk_loop() -> None:
    while core.RUNNING:
        time.sleep(core.SELF_TALK_CHECK_INTERVAL_SEC)

        if not core.SELF_TALK_ENABLED:
            continue

        with core.STATE_LOCK:
            now = time.time()
            idle_sec = now - core.LAST_USER_ACTIVITY
            next_at = core.NEXT_SELF_TALK_AT

        if idle_sec < core.SELF_TALK_IDLE_MIN_SEC:
            continue
        if now < next_at:
            continue

        if random.random() > core.SELF_TALK_TRIGGER_PROB:
            with core.STATE_LOCK:
                core.schedule_next_self_talk(initial=False)
            continue

        with MODEL_LOCK:
            try:
                line = core.generate_self_talk()
            except Exception:
                line = None

        with core.STATE_LOCK:
            core.LAST_SELF_TALK = time.time()
            core.schedule_next_self_talk(initial=False)

        if line:
            core.append_history("assistant", line)

            # self-talk から内省的記憶を抽出
            with MODEL_LOCK:
                try:
                    mem_text = core.extract_self_talk_memory(line)
                    if mem_text:
                        core.add_or_reinforce_memory(
                            mem_text,
                            kind="direct",
                            origin="self_talk",
                        )
                except Exception:
                    pass


HTML = f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{CHARACTER_NAME}</title>
  <style>
    :root {{
      --bg: #0f1115;
      --panel: #171a21;
      --panel-2: #1e2330;
      --text: #eef2f7;
      --muted: #9aa5b1;
      --accent: #98b7ff;
      --line: #2a3142;
      --user: #24304a;
      --assistant: #1b2130;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at top, #1a2130 0%, var(--bg) 40%);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      min-height: 100vh;
    }}
    .shell {{
      width: min(1100px, calc(100vw - 24px));
      margin: 12px auto;
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 12px;
      align-items: start;
    }}
    .card {{
      background: rgba(23, 26, 33, 0.92);
      border: 1px solid var(--line);
      border-radius: 20px;
      box-shadow: 0 12px 30px rgba(0,0,0,0.22);
      overflow: hidden;
      backdrop-filter: blur(10px);
    }}
    .sidebar {{
      padding: 18px;
      position: sticky;
      top: 12px;
      max-height: calc(100vh - 24px);
      overflow: auto;
    }}
    .avatar-wrap {{
      width: 100%;
      aspect-ratio: 1 / 1;
      background: linear-gradient(180deg, #22293a, #161b26);
      border: 1px solid var(--line);
      border-radius: 18px;
      display: grid;
      place-items: center;
      overflow: hidden;
      margin-bottom: 14px;
    }}
    .avatar-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .avatar-fallback {{
      width: 84px; height: 84px; border-radius: 999px;
      display: grid; place-items: center;
      background: linear-gradient(180deg, #95b6ff, #7998dd);
      color: #0e1524; font-size: 32px; font-weight: 700;
    }}
    .name {{ font-size: 24px; font-weight: 700; margin: 0 0 4px; }}
    .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
    .badge {{
      display: inline-block;
      padding: 6px 10px;
      border-radius: 999px;
      background: #20273a;
      border: 1px solid var(--line);
      color: var(--accent);
      font-size: 12px;
      margin-bottom: 16px;
    }}
    .section-title {{ font-size: 13px; color: var(--muted); margin: 16px 0 10px; }}
    .memory-list {{ display: grid; gap: 8px; max-height: 240px; overflow: auto; }}
    .memory-item {{
      border: 1px solid var(--line);
      background: #181d28;
      border-radius: 14px;
      padding: 10px 12px;
    }}
    .memory-text {{ font-size: 13px; line-height: 1.5; }}
    .memory-score {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
    .chat {{
      display: grid;
      grid-template-rows: auto 1fr auto;
      height: calc(100vh - 24px);
      min-height: 0;
    }}
    .chat-head {{
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      display: flex; align-items: center; justify-content: space-between;
    }}
    .chat-title {{ font-weight: 700; }}
    .chat-status {{ color: var(--muted); font-size: 12px; }}
    .messages {{
      padding: 18px;
      overflow: auto;
      display: grid;
      gap: 12px;
      min-height: 0;
    }}
    .row {{ display: flex; gap: 10px; align-items: flex-end; }}
    .row.user {{ justify-content: flex-end; }}
    .bubble {{
      max-width: min(720px, 84%);
      padding: 12px 14px;
      border-radius: 18px;
      line-height: 1.7;
      white-space: pre-wrap;
      word-break: break-word;
      border: 1px solid var(--line);
    }}
    .row.assistant .bubble {{ background: var(--assistant); border-bottom-left-radius: 8px; }}
    .row.user .bubble {{ background: var(--user); border-bottom-right-radius: 8px; }}
    .mini-avatar {{
      width: 34px; height: 34px; border-radius: 999px;
      display: grid; place-items: center;
      background: linear-gradient(180deg, #8fb3ff, #7896d4);
      color: #0e1524; font-size: 14px; font-weight: 700;
      flex: 0 0 auto;
      border: 1px solid rgba(255,255,255,0.08);
    }}
    .composer {{
      padding: 14px;
      border-top: 1px solid var(--line);
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      background: rgba(17, 20, 28, 0.96);
      position: sticky;
      bottom: 0;
      z-index: 2;
    }}
    textarea {{
      resize: none; min-height: 56px; max-height: 160px;
      padding: 14px 16px; border-radius: 16px;
      border: 1px solid var(--line);
      background: #111521; color: var(--text);
      outline: none; font: inherit;
    }}
    button {{
      align-self: end; height: 56px; min-width: 110px;
      border: 0; border-radius: 16px;
      background: linear-gradient(180deg, #9bb8ff, #7f9be0);
      color: #0f1726; font-weight: 700; cursor: pointer;
    }}
    button:disabled {{ opacity: 0.6; cursor: default; }}
    .muted {{ color: var(--muted); font-size: 12px; }}
    @media (max-width: 640px) {{
      .shell {{ grid-template-columns: 1fr; }}
      .sidebar {{ position: static; max-height: none; }}
      .chat {{
        height: 72vh;
        min-height: 72vh;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <aside class="card sidebar">
      <div class="avatar-wrap" id="avatarWrap">
        <div class="avatar-fallback">{CHARACTER_NAME[:1]}</div>
      </div>
      <h1 class="name">{CHARACTER_NAME}</h1>
      <div class="sub">ローカルで動く、静かな対話相手</div>
      <div class="badge">localhost:{PORT}</div>
      <div class="section-title">長期記憶</div>
      <div id="memoryList" class="memory-list">
        <div class="memory-item"><div class="memory-text muted">まだ少ないです。</div></div>
      </div>
    </aside>

    <main class="card chat">
      <div class="chat-head">
        <div class="chat-title">{CHARACTER_NAME} と話す</div>
        <div class="chat-status" id="statusText">待機中</div>
      </div>
      <div class="messages" id="messages"></div>
      <div class="composer">
        <textarea id="inputBox" placeholder="話しかける…"></textarea>
        <button id="expandBtn" type="button">もう少し</button>
        <button id="sendBtn">送信</button>
      </div>
    </main>
  </div>

  <script>
    const messagesEl = document.getElementById('messages');
    const memoryListEl = document.getElementById('memoryList');
    const inputBox = document.getElementById('inputBox');
    const sendBtn = document.getElementById('sendBtn');
    const statusText = document.getElementById('statusText');
    const avatarWrap = document.getElementById('avatarWrap');

    const knownIds = new Set();
    let sending = false;
    const spokenIds = new Set();
    const speechQueue = [];
    let speaking = false;
    let initialized = false;

    async function loadAvatar() {{
      try {{
        const res = await fetch('/avatar', {{ cache: 'no-store' }});
        if (!res.ok) return;
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        avatarWrap.innerHTML = `<img src="${{url}}" alt="avatar">`;
      }} catch (e) {{}}
    }}

    function splitTtsChunks(text) {{
      if (!text) return [];

      const minChars = Number({TTS_MIN_CHUNK_CHARS});

      // 全体が短ければそのまま
      if (text.length < minChars) {{
        return [text];
      }}

      // 改行だけでゆるく分割
      const lines = text
        .split(/\\n+/)
        .map(s => s.trim())
        .filter(Boolean);

      if (lines.length <= 1) {{
        return [text.trim()];
      }}

      // 短い行は次と結合して、ある程度まとまった長さで読む
      const chunks = [];
      let buffer = "";

      for (const line of lines) {{
        if (!buffer) {{
          buffer = line;
          continue;
        }}

        if (buffer.length < minChars) {{
          buffer += " " + line;
        }} else {{
          chunks.push(buffer);
          buffer = line;
        }}
      }}

      if (buffer) {{
        // 最後が短すぎるときは前と結合
        if (chunks.length && buffer.length < minChars) {{
          chunks[chunks.length - 1] += " " + buffer;
        }} else {{
          chunks.push(buffer);
        }}
      }}

      return chunks.length ? chunks : [text.trim()];
    }}

    function enqueueSpeech(id, text) {{
      if (!text || spokenIds.has(id)) return;

      spokenIds.add(id);

      const chunks = splitTtsChunks(text);
      chunks.forEach((chunk, index) => {{
        speechQueue.push({{
          id: `${{id}}:${{index}}`,
          text: chunk
        }});
      }});

      processSpeechQueue();
    }}

    async function processSpeechQueue() {{
      if (speaking || !speechQueue.length) return;
      speaking = true;
      const item = speechQueue.shift();

      try {{
        const res = await fetch('/api/tts', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ text: item.text }})
        }});
        if (!res.ok) throw new Error('tts failed');

        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);

        const cleanupAndNext = () => {{
          URL.revokeObjectURL(url);
          speaking = false;
          processSpeechQueue();
        }};

        audio.onended = cleanupAndNext;
        audio.onerror = cleanupAndNext;

        try {{
          await audio.play();
        }} catch (e) {{
          cleanupAndNext();
        }}
      }} catch (e) {{
        speaking = false;
        processSpeechQueue();
      }}
    }}

    function appendSingleMessage(item, speak = false) {{
      if (!item || knownIds.has(item.id)) return;

      knownIds.add(item.id);

      const row = document.createElement('div');
      row.className = `row ${{item.role}}`;
      row.dataset.messageId = String(item.id);

      if (item.role === 'assistant') {{
        const av = document.createElement('div');
        av.className = 'mini-avatar';
        av.textContent = '{CHARACTER_NAME[:1]}';
        row.appendChild(av);
      }}

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = item.content || '';
      row.appendChild(bubble);

      messagesEl.appendChild(row);
      messagesEl.scrollTop = messagesEl.scrollHeight;

      if (speak && item.role === 'assistant') {{
        enqueueSpeech(item.id, item.content || '');
      }}
    }}

    function replaceMessageId(oldId, newId) {{
      const row = messagesEl.querySelector(`[data-message-id="${{String(oldId)}}"]`);
      if (!row) return;

      row.dataset.messageId = String(newId);
      knownIds.delete(oldId);
      knownIds.add(newId);
    }}

    function renderMessages(items) {{
      let appended = false;
      for (const item of items) {{
        if (knownIds.has(item.id)) continue;
        knownIds.add(item.id);
        appended = true;

        const row = document.createElement('div');
        row.className = `row ${{item.role}}`;
        row.dataset.messageId = String(item.id);

        if (item.role === 'assistant') {{
          const av = document.createElement('div');
          av.className = 'mini-avatar';
          av.textContent = '{CHARACTER_NAME[:1]}';
          row.appendChild(av);
        }}

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.textContent = item.content || '';
        row.appendChild(bubble);

        messagesEl.appendChild(row);

        if (initialized && item.role === 'assistant') {{
          enqueueSpeech(item.id, item.content || '');
        }}
      }}

      if (appended) {{
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }}

      if (!initialized) initialized = true;
    }}

    function renderMemories(memories) {{
      if (!memories.length) {{
        memoryListEl.innerHTML = '<div class="memory-item"><div class="memory-text muted">まだ少ないです。</div></div>';
        return;
      }}
      memoryListEl.innerHTML = '';
      for (const item of memories) {{
        const wrap = document.createElement('div');
        wrap.className = 'memory-item';
        wrap.innerHTML = `
          <div class="memory-text"></div>
          <div class="memory-score">強度 ${{item.score.toFixed(2)}}</div>
        `;
        wrap.querySelector('.memory-text').textContent = item.text;
        memoryListEl.appendChild(wrap);
      }}
    }}

    async function refresh() {{
      if (sending) return;
      try {{
        const res = await fetch('/api/messages', {{ cache: 'no-store' }});
        const data = await res.json();
        renderMessages(data.messages || []);
        renderMemories(data.memories || []);

        const uiText = data.state?.ui_text;
        statusText.textContent = uiText || '待機中';
      }} catch (e) {{
        statusText.textContent = '接続待ち';
      }}
    }}

    async function sendMessage() {{
      const text = inputBox.value.trim();
      if (!text) return;

      inputBox.value = '';
      sendBtn.disabled = true;
      sending = true;
      statusText.textContent = '考え中…';

      // 先に user を仮表示
      const tempUserId = `temp-user-${{Date.now()}}`;
      appendSingleMessage(
        {{ id: tempUserId, role: 'user', content: text }},
        false
      );

      await new Promise(requestAnimationFrame);

      try {{
        const res = await fetch('/api/send', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ text }})
        }});

        const data = await res.json();
        if (!data.ok) throw new Error(data.error || 'send failed');

        // 仮IDを正式IDに差し替え
        replaceMessageId(tempUserId, data.user_message.id);

        // assistant は返ってきたら即表示・即発話
        appendSingleMessage(data.assistant_message, true);

        // 状態や記憶だけ同期
        await refresh();
      }} catch (e) {{
        removeMessageById(tempUserId);
        statusText.textContent = '送信失敗';
        console.error(e);
      }} finally {{
        sending = false;
        sendBtn.disabled = false;
        inputBox.focus();
      }}
    }}

    function removeMessageById(id) {{
      const row = messagesEl.querySelector(`[data-message-id="${{String(id)}}"]`);
      if (!row) return;

      row.remove();
      knownIds.delete(id);
    }}

    const expandBtn = document.getElementById('expandBtn');

    function getLastExchangeFromDom() {{
      const rows = [...document.querySelectorAll('.row')];
      let lastAssistant = null;
      let lastUser = null;

      for (let i = rows.length - 1; i >= 0; i--) {{
        const row = rows[i];
        const bubble = row.querySelector('.bubble');
        if (!bubble) continue;

        if (row.classList.contains('assistant') && !lastAssistant) {{
          lastAssistant = bubble.textContent || '';
        }} else if (row.classList.contains('user') && !lastUser) {{
          lastUser = bubble.textContent || '';
        }}

        if (lastUser && lastAssistant) break;
      }}

      return {{ user_text: lastUser, short_reply: lastAssistant }};
    }}

    async function expandReply() {{
      const payload = getLastExchangeFromDom();
      if (!payload.user_text || !payload.short_reply) return;

      expandBtn.disabled = true;
      statusText.textContent = 'もう少し話してる…';

      try {{
        const res = await fetch('/api/expand', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(payload)
        }});
        const data = await res.json();
        if (!data.ok) throw new Error(data.error || 'expand failed');
        await refresh();
      }} catch (e) {{
        statusText.textContent = '展開失敗';
        console.error(e);
      }} finally {{
        expandBtn.disabled = false;
      }}
    }}

    expandBtn.addEventListener('click', expandReply);
    
    sendBtn.addEventListener('click', sendMessage);
    inputBox.addEventListener('keydown', (e) => {{
      if (e.key === 'Enter' && !e.shiftKey) {{
        e.preventDefault();
        sendMessage();
      }}
    }});

    loadAvatar();
    refresh();
    setInterval(refresh, {POLL_INTERVAL_MS});
    inputBox.focus();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ShiroHTTP/0.2"

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self._send_bytes(body, "text/html; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/":
            self._send_html(HTML)
            return

        if path == "/api/messages":
            state = core.compute_state() if hasattr(core, "compute_state") else None
            self._send_json({
                "messages": load_history(),
                "memories": load_memories_for_ui(),
                "name": CHARACTER_NAME,
                "state": state,
            })
            return

        if path == "/avatar":
            if AVATAR_PATH and AVATAR_PATH.exists():
                body = AVATAR_PATH.read_bytes()
                suffix = AVATAR_PATH.suffix.lower()
                ctype = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }.get(suffix, "application/octet-stream")
                self._send_bytes(body, ctype)
                return
            self.send_error(404, "avatar not found")
            return

        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/send":
            try:
                payload = self._read_json()
                text = str(payload.get("text", "")).strip()
                if not text:
                    self._send_json({"ok": False, "error": "empty text"}, status=400)
                    return

                result = send_message(text)
                self._send_json({"ok": True, **result})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path == "/api/tts":
            try:
                payload = self._read_json()
                text = str(payload.get("text", "")).strip()
                if not text:
                    self._send_json({"ok": False, "error": "empty text"}, status=400)
                    return
                wav_bytes = synthesize_tts(text)
                self._send_bytes(wav_bytes, "audio/wav")
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path == "/api/expand":
            try:
                payload = self._read_json()
                user_text = str(payload.get("user_text", "")).strip()
                short_reply = str(payload.get("short_reply", "")).strip()

                if not user_text or not short_reply:
                    self._send_json({"ok": False, "error": "missing fields"}, status=400)
                    return

                reply = core.expand_reply(user_text, short_reply)
                core.append_history("assistant", reply)
                self._send_json({"ok": True, "reply": reply})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        self.send_error(404)

    def log_message(self, format: str, *args) -> None:
        return

def get_last_exchange() -> dict:
    history = load_history()
    last_user = None
    last_assistant = None

    for item in reversed(history):
        if item["role"] == "assistant" and last_assistant is None:
            last_assistant = item
        elif item["role"] == "user" and last_user is None:
            last_user = item

        if last_user and last_assistant:
            break

    return {
        "user": last_user,
        "assistant": last_assistant,
    }

def main() -> None:
    reload_web_settings()
    ensure_runtime()
    t = threading.Thread(target=self_talk_loop, daemon=True)
    t.start()

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"{CHARACTER_NAME} のWeb UIを起動: http://{HOST}:{PORT}")
    if ENABLE_TTS:
        print(f"AivisSpeech: {AIVIS_BASE} / style_id={AIVIS_STYLE_ID}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        core.RUNNING = False
        server.server_close()


if __name__ == "__main__":
    main()