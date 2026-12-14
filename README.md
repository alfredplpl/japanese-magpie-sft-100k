# Japanese Magpie SFT 100K

LLM-jp 4 8B Instruct をローカルで動かし、Magpieの手法で日本語の単一ターンの指示・応答ペアを生成するコードです。生成物は `data/` に保存します。[生成モデル](https://huggingface.co/llm-jp/llm-jp-4-8b-instruct) · [Magpie論文](https://arxiv.org/abs/2406.08464)

## 実行環境

Python 3.12、PyTorch 2.8.0（CUDA 12.8）、Transformers 5.19.0、`safetensors` を使用しました。RTX 3090でのBF16推論を確認済みです。モデルの重みは約17 GBです。CUDA対応版のPyTorchを用意したうえで、`transformers==5.19.0` と `safetensors` をインストールしてください。

## まず1,000件を生成する

```bash
python expand_magpie.py \
  --output data/sft-1000 \
  --checkpoint .cache/sft-1000/progress.sqlite3 \
  --short-only --count 1000 --seed 1337 --kv-blocks 160
```

取得済みのモデルを使う場合は `--model` にローカルのスナップショットを指定します。`--reference` に参照データセットのJSONLを渡すと、その中の質問との完全一致も除外します。参照データは照合にのみ使います。[参照に使用した公開データ](https://huggingface.co/datasets/llm-jp/magpie-sft-v1.0)

単純なバッチ推論で小規模な試行を行う場合は `generate_magpie.py`、連続バッチ推論や途中再開が必要な場合は `expand_magpie.py` を使います。各スクリプトの引数は `--help` で確認できます。

## 既存の1,000件を含めて10万件に拡張する

```bash
python expand_magpie.py \
  --pilot data/sft-1000 --output data/sft-100000 \
  --checkpoint .cache/sft-100000/progress.sqlite3 \
  --short-only --count 100000 --seed 73001 \
  --kv-blocks 160 --all-train --diversify-science
```

`--count` は既存データを含む合計件数です。`--all-train` は全件を `train.jsonl` にまとめます。`--diversify-science` は科学のプロンプトを力学、熱、化学、生物、地学など12分野に分散させます。SQLiteチェックポイントには採用レコードと進捗をバッチごとに保存し、中断時は同じコマンドで再開できます。GPUの空きメモリが少ない場合は `--kv-blocks` を下げて再開できます。

## 生成と選別

チャットテンプレートを空のユーザー入力欄まで与えて質問を生成し、同じローカルモデルで回答を生成します。`expand_magpie.py` では、正規化した質問・回答の完全重複、質問の文字3-gramによる類似重複、質問欄に混入した回答の固定パターンなどを除外します。採否はルールベースで、分類用のLLMは呼び出しません。

JSONLの各行には、正規化した質問のSHA-256を表す `id` と、`user`、`assistant` の順に並んだ `conversations` が入ります。生成条件と除外件数は出力先の `run.json` に記録します。
