"""
tts_client.py — TTSエンジン抽象レイヤー

対応エンジン:
  aivis      : AivisSpeech (Style-Bert-VITS2 ベース)
  gptsovits  : GPT-SoVITS

settings.json の "tts.engine" で切り替える。
省略時は "aivis"。

使い方:
    from tts_client import build_tts_client, TTSParams
    client = build_tts_client(cfg_fn)          # webui.py の core.cfg を渡す
    wav: bytes = client.synthesize("こんにちは", params)
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Callable, Any
from urllib import parse, request


# ──────────────────────────────────────────────
# パラメータ
# ──────────────────────────────────────────────

class TTSParams:
    """速度・音量などの発話パラメータをまとめる。"""
    __slots__ = ("speed", "volume", "pitch", "intonation")

    def __init__(
        self,
        speed: float = 1.0,
        volume: float = 1.0,
        pitch: float = 0.0,
        intonation: float = 1.0,
    ) -> None:
        self.speed = speed
        self.volume = volume
        self.pitch = pitch
        self.intonation = intonation

    def __repr__(self) -> str:
        return (
            f"TTSParams(speed={self.speed}, volume={self.volume}, "
            f"pitch={self.pitch}, intonation={self.intonation})"
        )


# ──────────────────────────────────────────────
# 共通テキスト正規化
# ──────────────────────────────────────────────

def normalize_tts_text(text: str) -> str:
    """読み上げ前のテキストを整形する。エンジン共通。"""
    text = text.strip()
    text = re.sub(r"\n+", "、", text)
    text = re.sub(r"\.{3,}", "……", text)
    text = re.sub(r"[、]{2,}", "、", text)
    text = re.sub(r"[。]{2,}", "。", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ──────────────────────────────────────────────
# 基底クラス
# ──────────────────────────────────────────────

class BaseTTSClient(ABC):
    """全エンジン共通インターフェース。"""

    @abstractmethod
    def synthesize(self, text: str, params: TTSParams) -> bytes:
        """テキストを WAV バイト列に変換して返す。"""
        ...

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """エンジン識別名を返す。ログ用。"""
        ...


# ──────────────────────────────────────────────
# AivisSpeech クライアント
# ──────────────────────────────────────────────

class AivisClient(BaseTTSClient):
    """
    AivisSpeech (Style-Bert-VITS2 ベース) クライアント。

    settings.json 対応キー:
      tts.base_url   : AivisSpeech の HTTP エンドポイント
      tts.style_id   : キャラクター／スタイル ID
      tts.timeout_sec: タイムアウト秒数
    """

    def __init__(self, base_url: str, style_id: int, timeout_sec: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.style_id = style_id
        self.timeout_sec = timeout_sec

    @property
    def engine_name(self) -> str:
        return "aivis"

    def synthesize(self, text: str, params: TTSParams) -> bytes:
        text = normalize_tts_text(text)
        if not text:
            raise ValueError("TTS テキストが空です")

        total_start = time.perf_counter()

        # ── 1. audio_query ──
        query_url = (
            f"{self.base_url}/audio_query"
            f"?speaker={self.style_id}&text={parse.quote(text)}"
        )
        q_req = request.Request(query_url, method="POST")
        q_start = time.perf_counter()
        with request.urlopen(q_req, timeout=self.timeout_sec) as resp:
            audio_query: dict = json.loads(resp.read().decode("utf-8"))
        q_elapsed = time.perf_counter() - q_start

        # ── 2. パラメータ上書き ──
        audio_query["speedScale"]      = round(params.speed,      3)
        audio_query["volumeScale"]     = round(params.volume,     3)
        audio_query["pitchScale"]      = round(params.pitch,      3)
        audio_query["intonationScale"] = round(params.intonation, 3)

        # ── 3. synthesis ──
        body = json.dumps(audio_query).encode("utf-8")
        synth_req = request.Request(
            f"{self.base_url}/synthesis?speaker={self.style_id}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        s_start = time.perf_counter()
        with request.urlopen(synth_req, timeout=self.timeout_sec) as resp:
            wav = resp.read()
        s_elapsed = time.perf_counter() - s_start

        total_elapsed = time.perf_counter() - total_start
        print(
            f"[TTS/aivis] total={total_elapsed:.2f}s "
            f"query={q_elapsed:.2f}s synth={s_elapsed:.2f}s "
            f"text_len={len(text)} wav_kb={len(wav)/1024:.1f}"
        )
        return wav


# ──────────────────────────────────────────────
# GPT-SoVITS クライアント
# ──────────────────────────────────────────────

class GPTSoVITSClient(BaseTTSClient):
    """
    GPT-SoVITS クライアント。
    GPT-SoVITS の API サーバーを別途起動しておく必要がある。

    起動例 (GPT-SoVITS 付属):
        python api_v2.py -a 127.0.0.1 -p 9880

    settings.json 対応キー:
      tts.gptsovits_url        : API エンドポイント (例: http://127.0.0.1:9880)
      tts.gptsovits_ref_audio  : 参照音声ファイルパス (フルパス)
      tts.gptsovits_ref_text   : 参照音声のテキスト
      tts.gptsovits_lang       : テキスト言語 (デフォルト: "ja")
      tts.timeout_sec          : タイムアウト秒数

    速度パラメータについて:
      GPT-SoVITS v2 の /tts エンドポイントは speed_factor を受け付ける。
      volume と pitch は API 側に対応パラメータがないため無視される。
    """

    def __init__(
        self,
        base_url: str,
        ref_audio_path: str,
        ref_text: str,
        lang: str,
        timeout_sec: int,
    ) -> None:
        self.base_url       = base_url.rstrip("/")
        self.ref_audio_path = ref_audio_path
        self.ref_text       = ref_text
        self.lang           = lang
        self.timeout_sec    = timeout_sec

    @property
    def engine_name(self) -> str:
        return "gptsovits"

    def synthesize(self, text: str, params: TTSParams) -> bytes:
        text = normalize_tts_text(text)
        if not text:
            raise ValueError("TTS テキストが空です")

        total_start = time.perf_counter()

        # GPT-SoVITS v2 /tts エンドポイント
        payload = {
            "text":              text,
            "text_lang":         self.lang,
            "ref_audio_path":    self.ref_audio_path,
            "prompt_text":       self.ref_text,
            "prompt_lang":       self.lang,
            "speed_factor":      round(params.speed, 3),
            "streaming_mode":    False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/tts",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with request.urlopen(req, timeout=self.timeout_sec) as resp:
            wav = resp.read()

        total_elapsed = time.perf_counter() - total_start
        print(
            f"[TTS/gptsovits] total={total_elapsed:.2f}s "
            f"text_len={len(text)} wav_kb={len(wav)/1024:.1f}"
        )
        return wav


# ──────────────────────────────────────────────
# ファクトリ
# ──────────────────────────────────────────────

CfgFn = Callable[[str, Any], Any]


def build_tts_client(cfg: CfgFn) -> BaseTTSClient:
    """
    settings.json の内容から適切なクライアントを組み立てて返す。

    引数:
        cfg: chat.cfg と同じシグネチャの関数 cfg(path, default) -> value

    例:
        import chat as core
        client = build_tts_client(core.cfg)
    """
    engine: str = str(cfg("tts.engine", "aivis")).lower()
    timeout_sec: int = int(cfg("tts.timeout_sec", 180))

    if engine == "gptsovits":
        return GPTSoVITSClient(
            base_url       = str(cfg("tts.gptsovits_url", "http://127.0.0.1:9880")),
            ref_audio_path = str(cfg("tts.gptsovits_ref_audio", "")),
            ref_text       = str(cfg("tts.gptsovits_ref_text", "")),
            lang           = str(cfg("tts.gptsovits_lang", "ja")),
            timeout_sec    = timeout_sec,
        )

    # デフォルト: aivis
    return AivisClient(
        base_url   = str(cfg("tts.base_url", "http://127.0.0.1:10101")),
        style_id   = int(cfg("tts.style_id", 1920374592)),
        timeout_sec = timeout_sec,
    )
