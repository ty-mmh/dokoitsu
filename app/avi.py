import json
from urllib import request, parse

BASE = "http://127.0.0.1:10101"
STYLE_ID = 1920374592

text = "こんにちは。しろです。"

# 1) audio_query
query_url = f"{BASE}/audio_query?speaker={STYLE_ID}&text={parse.quote(text)}"
req = request.Request(query_url, method="POST")
with request.urlopen(req) as resp:
    audio_query = json.loads(resp.read().decode("utf-8"))

# 2) synthesis
body = json.dumps(audio_query).encode("utf-8")
req = request.Request(
    f"{BASE}/synthesis?speaker={STYLE_ID}",
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with request.urlopen(req) as resp:
    wav_bytes = resp.read()

with open("sample.wav", "wb") as f:
    f.write(wav_bytes)