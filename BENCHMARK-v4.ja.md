[![한국어](https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8B949E?style=flat-square)](BENCHMARK-v4.md) [![English](https://img.shields.io/badge/English-8B949E?style=flat-square)](BENCHMARK-v4.en.md) [![日本語](https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-0969DA?style=flat-square)](BENCHMARK-v4.ja.md)

[← README](README.ja.md)

---

# 📊 BENCHMARK v4 · APEX-3（MoE 21B · アクティブ 3.36B）

> APEX-2 とは別系列です。トークナイザー(SuperBPE 204,800)から新しく学習し、コードはこのリポジトリの [`apex3/`](apex3/) にあります。思考モードなしですぐに答える **no-think 専用** モデルとして公開しました。

| | |
|:--|:--|
| 🆕 **最終** | SFT v4 → DPO v3 → RLVR v1 · 事前学習終了 2026-10-26 |
| 📦 **モデル** | APEX-3 · Decoder-only MoE · 合計 **20.99B**(トークンあたりアクティブ **3.36B**、入力埋め込み込みで 3.88B) |
| 🤗 **公開** | [huggingface.co/YOON1v/Apex-3](https://huggingface.co/YOON1v/Apex-3) — `transformers` 4.53 以上(`trust_remote_code=True`)、vLLM・SGLang はまだ未対応 |
| 🧱 **中間チェックポイント** | [huggingface.co/YOON1v/Apex-3-59B-stable](https://huggingface.co/YOON1v/Apex-3-59B-stable) — decay 直前(59B トークン)の学習状態そのままの原本、事前学習の継続・研究用(推論用ではありません) |
| 🧪 **評価** | loglikelihood 6種 · 生成 6種(自前 gen_eval)· 標準ハーネス(EvalPlus · lm-eval) |
| ✅ **結論** | Pretrain 70.0B → SFT → DPO → RLVR(コード)完了。思考モードはループ問題のためオフにして公開(§7) |

### 目次

1. [ひと目で](#1-ひと目で)
2. [モデルカード](#2-モデルカード)
3. [学習過程](#3-学習過程)
4. [データセット](#4-データセット)
5. [採点方法](#5-採点方法)
6. [APEX-2との比較](#6-apex-2との比較)
7. [no-think モード](#7-no-think-モード)
8. [後続学習の段階別記録](#8-後続学習の段階別記録)
9. [制限](#9-制限)

---

## 1. ひと目で

すべて最終チェックポイントを BF16 で自前測定した値で、各数字は 1 回の実行値です。後続学習の設定(DPO・RLVR の LR、データ)を選ぶ際にこのベンチマークの一部を見たため、手を加えていないテストスコアではなく **開発用スコア** としてご覧ください。MMLU は測定していません。

**loglikelihood**(0-shot、評価セット全体、チャットテンプレートなし、lm-eval 0.4.13)

| ベンチマーク | 問数 | acc | acc_norm |
|:--|--:|--:|--:|
| HellaSwag | 10,042 | 44.5 | **58.9** |
| ARC-Challenge | 1,172 | 39.2 | **42.4** |
| ARC-Easy | 2,376 | **73.3** | 71.9 |
| PIQA | 1,838 | 73.7 | **74.5** |
| WinoGrande | 1,267 | **60.5** | — |
| LAMBADA (OpenAI) | 5,153 | **55.0**(perplexity 12.0)| — |

**生成**(自前 gen_eval · `/no_think` システムメッセージ · greedy · 新規トークン最大 8,192)

| ベンチマーク | 問数 | スコア | 8,192 上限に達した割合 |
|:--|--:|--:|--:|
| GSM8K | 1,319 | **35.6** pass@1 | 0.2% |
| MATH-500 | 500 | **28.4** pass@1 | 3.0% |
| HumanEval+ | 164 | **26.8** pass@1 | 1.2% |
| MBPP+ | 378 | **43.4** pass@1 | 0.0% |
| IFEval | 520 | 12.9 prompt-level | 17.7% |
| LiveCodeBench v5 (300問) | 300 | 7.0 pass@1 | 0.0% |

**標準ハーネス**(EvalPlus 0.3.1 · lm-eval 0.4.13 · `/no_think` · greedy · 0-shot)

| ベンチマーク | スコア | 新規トークン上限 | 上限に達した割合 |
|:--|--:|--:|--:|
| HumanEval (base テスト) | 28.0 pass@1 | 768 | 7.9% |
| HumanEval+ | 22.6 pass@1 | 768 | 7.9% |
| MBPP (base テスト) | 45.0 pass@1 | 768 | 10.1% |
| MBPP+ | 38.1 pass@1 | 768 | 10.1% |
| GSM8K CoT 0-shot (flexible extract) | 34.4 | 256 | 13.9% |
| GSM8K CoT 0-shot (flexible extract) | **35.3** | 2,048 | 0.3% |
| MATH-500 0-shot (math_verify) | 18.2 | 256 | 65.8% |
| MATH-500 0-shot (math_verify) | **25.6** | 2,048 | 3.6% |
| IFEval prompt strict / instruction strict (541問) | 16.6 / 29.1 | 1,280 | 23.3% |
| IFEval prompt loose / instruction loose (541問) | 18.1 / 30.8 | 1,280 | 23.3% |

- ハーネスごとに回答の抽出方法と生成上限が異なるため、同じベンチマークでもスコアが変わります。上限が短い行は「上限に達した割合」も合わせてご覧ください(MATH-500 の 256 トークンでは 65.8% が途中で切れます)。
- 上記の実行で、思考ブロック(`<|think|>`)を開いた回答は 1 件もありませんでした。

## 2. モデルカード

| 項目 | 値 |
|:--|:--|
| 構造 | Decoder-only Transformer、30層 · d_model 2,560。最初の 1 層は dense FFN(幅 10,240)、残りの 29 層は MoE |
| アテンション | GQA 20Q / 4KV、head_dim 128、QK-Norm。**sliding window(1,024)5層 : global 1層** の繰り返し |
| 位置 | RoPE θ = 10,000(local)/ 1,000,000(global)· コンテキスト **8,192**(拡張していません) |
| MoE | ルーティング expert **64個 top-4**(expert 幅 1,280)+ **共有 expert 1個**(幅 5,120、すべてのトークンが通過) |
| ルーター | sigmoid ルーター。負荷分散は gradient の外で更新する選択 bias が主に担い、小さなシーケンス単位の balance loss が補助。ルーターは FP32 を維持 |
| 語彙 | **SuperBPE 204,800**(トークンが複数の単語にまたがれる → 事前学習ミックス基準で、同じサイズの通常の BPE よりトークンが約 21% 少ない)。埋め込み–出力層は tie しない |
| 重み | BF16 39.1 GiB(48GB 以上の GPU を推奨) |
| HF 形式 | 独自アーキテクチャ `Apex3ForCausalLM`(`trust_remote_code=True`)。transformers 4.53.0 · 4.57.6 · 5.20.2 · 5.21.0 で、学習コードと logits · greedy の結果が一致することを確認(CPU、短いテストプロンプト) |

| 構成(config.json 基準の計算、norm を除く)| パラメータ |
|:--|--:|
| アテンション(30層)| 471.9M |
| dense FFN(1層)| 78.6M |
| ルーティング expert(29 × 64 × 3 × 2560 × 1280)| 18,245.2M |
| 共有 expert(29 × 3 × 2560 × 5120)| 1,140.3M |
| ルーター | 4.8M |
| 入力埋め込み / 出力層 | 524.3M / 524.3M |
| **合計** | **≈ 20.99B** |
| **トークンあたりアクティブ** | **≈ 3.36B**(入力埋め込み込みで 3.88B)|

## 3. 学習過程

**事前学習**(70.0B トークン · 12,268 optimizer step)

| 段階 | トークン | ハードウェア | 期間(2026、UTC)| LR | 精度 |
|:--|:--|:--|:--|:--|:--|
| 1 | 0 → 4.0B | GH200 1枚 | 10/6 – 10/9 | 2,000 step 線形 warmup → 4e-4 | BF16 |
| 2 | 4.0B → 59.0B | GH200 2–3枚、DiLoCo | 10/9 – 10/24 | 4e-4 固定 | FP8 |
| 3 (decay) | 59.0B → 70.0B | GH200 3枚、DiLoCo | 10/24 – 10/26 | 4e-4 → 0 線形 | FP8 |

- シーケンス 8,192 トークン。global batch は最初の 33B トークンの間に 2M → 8M トークンへ増やしました。
- DiLoCo: 1B トークンごとにワーカー間で重みの差を交換し、outer optimizer は Nesterov SGD(LR 0.7、momentum 0.9)。第 3 段階の最後の同期の直前にワーカー 1 台が落ちたため、最後の平均は 2 台だけで行い、最後の 1B 区間は計画トークンの約 2/3 しか回りませんでした。
- Optimizer: 重み行列は **Muon**(momentum 0.95、Nesterov)、埋め込み · 出力層 · norm · ルーターは AdamW(β 0.9/0.95、ε 1e-8)。weight decay 0.1、grad clip 1.0、peak LR 4e-4。
- FP8: アテンション · 共有 expert · dense 層の linear を tensor-wise FP8 に(FLOPs の約半分)。ルーティング expert · ルーター · 出力層はより高い精度を維持。
- メモリ配置: FP32 master 重み · gradient 蓄積 · optimizer state は GH200 の CPU メモリに、BF16 の作業用重みは GPU に置きます。
- スループット: ログ基準で GPU あたり MFU 約 50%。

**後続学習**(GH200 1枚)

| 段階 | データ | 設定 |
|:--|:--|:--|
| SFT v4 | 496,470 会話 · 0.958B トークン、8,192 トークン行に packing。約 70% は思考ブロックを維持(3,072 トークン以下が中心、それより長いものは推論会話の 20% 以内)、約 30% は no-think 形式に変換 | 1 epoch、64行 × 1,811 step、LR 2e-5、約 15 時間 |
| DPO v3 | 選好ペア 3,608 個、すべて no-think 形式。on-policy 1,626 ペア(SFT モデルの回答を検証器で採点、正解を chosen · 誤答/途中で切れた回答を rejected)+ off-policy 1,982 ペア(思考を除いた Dolci-Think-DPO、oasst2)| 2 epoch、122 step、LR 1e-5、長さ正規化 loss(β 5)、SFT 項 0.1 |
| RLVR v1 | **コード専用 GRPO**。DeepCoder-Preview · TACO-verified のプロンプト、ネットワーク遮断のサンドボックスでテストを実行して採点 | 64 プロンプト × 8 サンプル × 120 step、LR 2e-6、KL 0.02、新規トークン最大 2,048、temperature 1.0。思考ブロックを開くと報酬 −0.5 |

## 4. データセット

**事前学習 第1–2段階**(0 → 59B)

| 分野 | 比率 | ソース |
|:--|--:|:--|
| Web | 40% | FineWeb-Edu, DCLM-baseline |
| コード | 35% | Stack-Edu, The Stack v2 (permissive), StarCoderData, StarCoder2 extras, SwallowCode-v2 |
| 数学 | 6% | FineMath, OpenWebMath, MegaMath (web), SwallowMath-v2 |
| 論文 | 6% | peS2o |
| 教育用 PDF | 5% | FinePDFs-Edu(英語)|
| 医学 | 3% | PubMed / PMC Open Access(商用利用可能な部分)|
| 教科書 | 2% | Cosmopedia v2 |
| Q&A | 2% | StackExchange |
| 百科 / 書籍 | 1% | Wikipedia, PG-19 |

**事前学習 第3段階**(59B → 70B、decay)

| 分野 | 比率 |
|:--|:--|
| コード | 45%(Stack-Edu 20、SwallowCode-v2 20、一般コード 5)|
| 数学 | 25%(SwallowMath-v2 15、FineMath 10)|
| 指示 / 推論 | 10%(OpenMathReasoning、OpenCodeReasoning、OpenScienceReasoning-2、FLAN)|
| 教科書 | 5% |
| 最上位品質の Web | 5% |
| 論文 | 4% |
| Q&A | 3% |
| 教育用 PDF | 3% |

- コードは permissive ライセンスのものだけを残し、秘密鍵 · 個人情報を除去しました。評価セット 24 種と 13-gram で重なる文書は除きました。
- 合成データ: SwallowCode-v2 · SwallowMath-v2(Qwen3-235B-A22B による書き換え)、Cosmopedia v2(Mixtral-8x7B-Instruct)、推論セット(DeepSeek-R1、QwQ-32B が生成)。

**SFT v4**(トークン比率)

SYNTHETIC-1 33% · OpenMathReasoning 22% · OpenR1-Math 16% · OpenScienceReasoning-2 12% · AceReason-1.1-SFT コード·数学 8% · OpenCodeReasoning 5% · OpenThoughts3 3% · LIMO

- 数学 · コード · 科学 · 一般推論の会話が大部分で、日常会話や指示追従のデータはほとんどありません。IFEval のスコアが低いのもここに表れています。
- 評価セットと 13-gram で重なる SFT 会話 1,599 件(汚染除去前の 503,204 件の 0.3%)を除きました。
- 出所フィールドに GPT · Claude · Gemini · Llama · Orca · OpenMath-2 系の生成器が記載された行は除外しました。ただし、すべてのソースの生成器を 1 つずつ確認したわけではありません(例: LIMO)。

**DPO プロンプト**(on-policy ペア): OpenR1-Math, DeepScaleR, DeepCoder, TACO-verified, Nemotron-RL instruction following, RLVR-GSM-MATH-IF, Dolci-Think-RL

## 5. 採点方法

- 生成ベンチマークはチャットターンに問題を入れ、システムメッセージは `/no_think` だけにします。greedy デコーディング。
- 数学は `\boxed{}` 内の最終回答を数学採点器で、コードはネットワーク遮断のサンドボックスでベンチマークのテストを実行して採点しました。

| ベンチマーク | 方式 |
|:--|:--|
| HellaSwag · ARC · PIQA · WinoGrande · LAMBADA | lm-eval loglikelihood、チャットテンプレートなし。`acc_norm` は回答の log-likelihood を文字数で割った値 |
| WinoGrande | partial scoring(各選択肢を空欄に入れ、共通の後半部分を採点)|
| LAMBADA | 最後の単語のすべてのトークンが greedy 予測と一致したときだけ正解。SuperBPE トークンは単語境界をまたげるため、**他のトークナイザーのモデルとの比較用の数字としては使わないでください** |
| gen_eval IFEval | 自前実装の指示チェック、prompt-level。541 問のうちプロンプト長の上限を超える 21 問を除いた 520 問 |
| gen_eval LiveCodeBench | v5 でテストのある 878 問のうち、DeepCoder-Preview の評価 split から選んだ固定 300 問(stdin · call-based)。ベンチマーク全体でも公式ハーネスでもありません |
| HumanEval(+) · MBPP(+) | EvalPlus 0.3.1、チャットプロンプト、新規トークン 768 |
| GSM8K · MATH-500 · IFEval | lm-eval 0.4.13、チャットテンプレート、新規トークン 256 / 2,048(IFEval は 1,280)|

- 汚染除去: 事前学習 · 後続学習のデータとも、評価セットと 13-gram で重なる文書を除きました。ただしこれは下限にすぎず、decay 段階の FLAN には ARC · HellaSwag の学習 split が含まれている可能性があります。

## 6. APEX-2との比較

評価方式がそれぞれ異なるため、**おおよその比較** としてご覧ください。APEX-2 は vLLM greedy · チャットテンプレート · プロンプト+回答 ≤ 4,096 トークン([BENCHMARK v3](BENCHMARK-v3.ja.md))、APEX-3 は上の §1 の方式です。

| | **APEX-3** | APEX-2 SFT |
|:--|--:|--:|
| 合計 / アクティブ パラメータ | **20.99B / 3.36B** | 3.87B / 1.45B |
| 事前学習トークン | 70.0B | **86.5B** |
| トークナイザー | SuperBPE 204,800 | Qwen3 151,936 |
| コンテキスト | **8,192** | 4,096 |
| 後続学習 | SFT → DPO → RLVR | SFT(DPO 廃止)|
| HumanEval | 28.0 | **43.9** |
| HumanEval+ | 22.6 (gen_eval 26.8) | **41.5** |
| MBPP | 45.0 | **56.3** |
| MBPP+ | 38.1 (gen_eval 43.4) | **48.9** |
| GSM8K | 35.3 (gen_eval **35.6**) | 32.4 |
| MATH-500 | 25.6 (gen_eval **28.4**) | 21.0 |
| IFEval prompt strict | 16.6 | **44.7** |
| HellaSwag (acc_norm) | 58.9 | **62.2** |
| ARC-e (acc_norm) | **71.9** | 64.1 |
| ARC-c (acc_norm) | **42.4** | 38.4 |
| PIQA (acc_norm) | 74.5 | **74.8** |
| WinoGrande (acc) | 60.5 | **61.8** |
| MMLU (5-shot) | — | 28.6 |

<sub>APEX-3 の HumanEval/MBPP は EvalPlus(新規トークン 768)、GSM8K/MATH-500 は lm-eval(新規トークン 2,048)、括弧内は自前 gen_eval(8,192)の値です。LiveCodeBench は問題セットが異なるため(APEX-3: v5 固定 300 問、APEX-2: v5–v6 の 2024-08 以降 342 問)、表から除きました。LAMBADA はトークナイザーが異なるため比較しません。</sub>

- 数学(GSM8K · MATH-500)と ARC は APEX-3 が高く、コードと IFEval は APEX-2 が高いです。
- IFEval の差が最も大きいです。APEX-2 SFT 第2段階には精密な指示追従データが 20% 入っていましたが、APEX-3 SFT v4 は推論データ中心で、指示追従データがほとんどありませんでした(§4)。
- APEX-3 のコードハーネスは、新規トークン 768 で 7.9~10.1% が途中で切れました。上限を 8,192 に増やした gen_eval では HumanEval+ 26.8 · MBPP+ 43.4 です。

## 7. no-think モード

APEX-3 は思考ブロックなしですぐに答えます。トークナイザーには `<|think|>` · `<|/think|>` トークンがあり、SFT データの 70% が長い推論を含んでいましたが、公開モデルは思考なしでのみ学習 · 評価しました。

- **なぜオフにしたか**: SFT モデルの思考モードは、推論を終えられず 8K 上限までループし続けることが多くありました(GSM8K 44%、MATH-500 76%、HumanEval+ 61%、IFEval 89%)。一方、no-think モードの方がコード · MATH-500 · IFEval でスコアが高かったため、DPO · RLVR は no-think でのみ回しました。
- **形式**: システムターンには `/no_think` だけを置きます。システムメッセージを渡さなければ、チャットテンプレートが自動で入れます。

```
<|system|>/no_think<|end|><|user|>...<|end|><|assistant|>answer<|end|>
```

- ユーザーがシステムメッセージを直接渡した場合は、`/no_think` + 空行 + ユーザーのテキストに結合します。この組み合わせは学習 · 評価していないため、システムプロンプトにうまく従わないことがあります。
- `apply_chat_template(..., no_think=False)` は追加学習も評価もしていないモードなので、推奨しません。
- ツール呼び出しは学習していません。テンプレートは `apex3-chat-v1` 形式でツール定義 · 結果をレンダリングできますが、ツール使用能力は学習 · 測定していません。
- テンプレートはメッセージ本文中の特殊トークン文字列を壊すため、ユーザーのテキストで制御トークンを偽造することはできません。

## 8. 後続学習の段階別記録

| 段階 | 変わったこと |
|:--|:--|
| SFT v4 | no-think モードで、生成ベンチマークの回答の **10.5%** が 8,192 上限に達する(繰り返しループ)|
| DPO v3 | 上限に達した割合 10.5% → **3.6%**、平均回答長は半分に |
| RLVR v1(コード)| MBPP+ · LiveCodeBench は約 +1 点。その代わり lm-eval MATH-500(2,048 トークン)は 28.2 → 25.6、EvalPlus HumanEval+ は 23.8 → 22.6 に低下。残りはノイズの範囲 |

- APEX-2 のときは、off-policy DPO(22万ペア)が回答を 2.3 倍長くしたため廃止しました([BENCHMARK v3 §7](BENCHMARK-v3.ja.md#7-dpo--rlvr-記録))。APEX-3 では on-policy ペアを混ぜ、誤答 · 途中で切れた回答を rejected にしたところ、逆に回答が短くなりループが減りました(原因は推定)。

## 9. 制限

- 小さな予算のモデルです(アクティブ 3.36B、事前学習 70B トークン)。知識が乏しく、事実 · 名前 · 数字 · 引用でハルシネーションが頻繁に起こります。
- 指示追従が弱いです。「ちょうど 3 段落」「カンマなしで」のような制約をよく外します(IFEval prompt-level 13–17%)。
- コードは簡単な関数レベルです(HumanEval+ 22.6–26.8、MBPP+ 38.1–43.4)。実戦 · 競技プログラミングはほとんど解けません(LiveCodeBench 7.0)。
- 数学は学校レベルです。GSM8K は約 1/3、MATH-500 は約 1/4 を解きます。
- 英語中心(+ コード · 数学)。ほかの言語は学習目標ではありませんでした。
- コンテキスト 8,192 トークン。
- 長い回答が繰り返しループに陥ることがあります(gen_eval の IFEval の回答の 17.7% が 8,192 上限に達しました)。トークン上限と繰り返しペナルティ · 停止条件を併用することを推奨します。
- SuperBPE トークンが単語境界をまたげるため、プロンプトが単語の途中で終わると(コード補完、FIM)結果が悪くなることがあります。サービング時は token healing が役立ちます。
- 安全性チューニング · RLHF は行っていません。有害なリクエストを拒否すると期待してはいけません。
