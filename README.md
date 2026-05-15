# しろ

ローカルLLMで動く、静かな対話相手。

有能すぎる秘書ではなく、いつでも話しかけられる存在。
Windows PC上で完結し、外部サービスに依存しない。

## 構成

```
app/
  chat.py              # コア（記憶・状態・LLM呼び出し・自発発話）
  webui.py             # WebUI サーバー（HTTP + TTS連携）
  persona.txt          # 表現層（動的・対話から書き換わりうる）
  principles.txt       # 不変コア（存在定義・振る舞い・禁止事項）
  settings.example.json  # 設定テンプレート
  data/
    memories.json          # 関係記憶（浮遊〜沈殿）
    lived_background.json  # 背景記憶（沈着済み）
    chatlogs/history.jsonl # 会話ログ
docs/
  design_*.md          # 設計ドキュメント
```

## 必要なもの

- Python 3.12+
- [llama.cpp](https://github.com/ggerganov/llama.cpp) の `llama-server`（またはOpenAI互換APIを返すローカルLLMサーバー）
- GGUFモデルファイル
- （任意）[AivisSpeech](https://aivis-project.com/) — 音声合成を使う場合

## セットアップ

```bash
# 1. settings.json を用意
cp app/settings.example.json app/settings.json
# 必要に応じて編集（モデル名、APIポート、TTS設定など）

# 2. llama-server を起動
llama-server -m <model.gguf> --port 8080 -c 8192

# 3. しろを起動
python app/webui.py
```

ブラウザで `http://127.0.0.1:7860` を開く。

## 記憶システム

対話から記憶を抽出し、三種別で管理する。

| 種別 | 内容 | 例 |
|------|------|----|
| direct | しろ自身についての気づき | 説明が少し長くなりがち |
| other | ユーザーについて知ったこと | 静かな夜が好き |
| meta | ユーザーからどう見られているか | わかりやすいと言われた |

記憶は時間経過と反復で変化する。

```
浮遊（抽出直後）→ 沈殿（強化・減衰）→ 沈着（背景記憶へ定着）
```

沈着した記憶は `lived_background.json` に蓄積され、しろの読みの一部になる。

## 自発発話（self-talk）

ユーザーが一定時間無言のとき、しろが自発的に話すことがある。
声かけだけでなく、内省や記憶の反芻も含む。
self-talk から生まれた気づきは `direct` 記憶として蓄積される。

## 主体影濃度

`direct`（自己認識）と `meta`（他者からの評価）の沈着記憶を比較し、ズレを検出する。
ズレが見つかると、`persona.txt` に傾向として反映される。
これは意図的な演出ではなく、対話の中から暗黙的に浮かび上がるもの。

## 設計思想

persona.txt は動的な表現層で、対話を通じて変化しうる。
principles.txt は不変のコアで、コードから書き換えられることはない。

理論的な背景として主体影理論（SST）や相対人格モデル（RPM）が隣接するが、
しろはそれらの実装ではなく、同じ地点から別方向に伸びた並走者。
理論は設計の根拠ではなく補助線として参照される。

詳細は `docs/` 配下の設計ドキュメントを参照。

## テスト

```bash
python -m unittest discover -s app -p "test_*.py"
```

## ライセンス

[AGPL-3.0](LICENSE)
