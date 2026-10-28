[![한국어](https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8B949E?style=flat-square)](BENCHMARK-v4.md) [![English](https://img.shields.io/badge/English-0969DA?style=flat-square)](BENCHMARK-v4.en.md) [![日本語](https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-8B949E?style=flat-square)](BENCHMARK-v4.ja.md)

[← README](README.en.md)

---

# 📊 BENCHMARK v4 · APEX-3 (MoE 21B · 3.36B active)

> A different line from APEX-2. The tokenizer (SuperBPE 204,800) was trained from scratch too, and the code lives in this repository's [`apex3/`](apex3/). It is released as a **no-think-only** model that answers directly, without a thinking mode.

| | |
|:--|:--|
| 🆕 **Final** | SFT v4 → DPO v3 → RLVR v1 · pretraining ended 2026-10-26 |
| 📦 **Model** | APEX-3 · Decoder-only MoE · **20.99B** total (**3.36B** active per token, 3.88B with the input embedding) |
| 🤗 **Released** | [huggingface.co/YOON1v/Apex-3](https://huggingface.co/YOON1v/Apex-3) — `transformers` 4.53 or later (`trust_remote_code=True`), vLLM and SGLang not supported yet |
| 🧱 **Intermediate checkpoint** | [huggingface.co/YOON1v/Apex-3-59B-stable](https://huggingface.co/YOON1v/Apex-3-59B-stable) — raw training state just before decay (59B tokens), for continued pretraining and research (not for inference) |
| 🧪 **Evaluation** | 6 loglikelihood · 6 generation (own gen_eval) · standard harnesses (EvalPlus · lm-eval) |
| ✅ **Outcome** | Pretrain 70.0B → SFT → DPO → RLVR (code) done. Thinking mode was turned off because of loops and released that way (§7) |

### Contents

1. [At a glance](#1-at-a-glance)
2. [Model card](#2-model-card)
3. [Training](#3-training)
4. [Datasets](#4-datasets)
5. [Scoring](#5-scoring)
6. [Comparison with APEX-2](#6-comparison-with-apex-2)
7. [no-think mode](#7-no-think-mode)
8. [Post-training log by stage](#8-post-training-log-by-stage)
9. [Limitations](#9-limitations)

---

## 1. At a glance

Everything was measured directly on the final checkpoint in BF16, and each number is a single run. Because some of these benchmarks were seen while choosing post-training settings (DPO · RLVR LR, data), treat them as **development scores**, not untouched test scores. MMLU was not measured.

**loglikelihood** (0-shot, full eval sets, no chat template, lm-eval 0.4.13)

| Benchmark | Items | acc | acc_norm |
|:--|--:|--:|--:|
| HellaSwag | 10,042 | 44.5 | **58.9** |
| ARC-Challenge | 1,172 | 39.2 | **42.4** |
| ARC-Easy | 2,376 | **73.3** | 71.9 |
| PIQA | 1,838 | 73.7 | **74.5** |
| WinoGrande | 1,267 | **60.5** | — |
| LAMBADA (OpenAI) | 5,153 | **55.0** (perplexity 12.0) | — |

**Generation** (own gen_eval · `/no_think` system message · greedy · up to 8,192 new tokens)

| Benchmark | Items | Score | Share hitting the 8,192 limit |
|:--|--:|--:|--:|
| GSM8K | 1,319 | **35.6** pass@1 | 0.2% |
| MATH-500 | 500 | **28.4** pass@1 | 3.0% |
| HumanEval+ | 164 | **26.8** pass@1 | 1.2% |
| MBPP+ | 378 | **43.4** pass@1 | 0.0% |
| IFEval | 520 | 12.9 prompt-level | 17.7% |
| LiveCodeBench v5 (300 problems) | 300 | 7.0 pass@1 | 0.0% |

**Standard harnesses** (EvalPlus 0.3.1 · lm-eval 0.4.13 · `/no_think` · greedy · 0-shot)

| Benchmark | Score | New-token limit | Share hitting the limit |
|:--|--:|--:|--:|
| HumanEval (base tests) | 28.0 pass@1 | 768 | 7.9% |
| HumanEval+ | 22.6 pass@1 | 768 | 7.9% |
| MBPP (base tests) | 45.0 pass@1 | 768 | 10.1% |
| MBPP+ | 38.1 pass@1 | 768 | 10.1% |
| GSM8K CoT 0-shot (flexible extract) | 34.4 | 256 | 13.9% |
| GSM8K CoT 0-shot (flexible extract) | **35.3** | 2,048 | 0.3% |
| MATH-500 0-shot (math_verify) | 18.2 | 256 | 65.8% |
| MATH-500 0-shot (math_verify) | **25.6** | 2,048 | 3.6% |
| IFEval prompt strict / instruction strict (541 items) | 16.6 / 29.1 | 1,280 | 23.3% |
| IFEval prompt loose / instruction loose (541 items) | 18.1 / 30.8 | 1,280 | 23.3% |

- Answer extraction and generation limits differ per harness, so the same benchmark scores differently. For rows with a short limit, check the "share hitting the limit" too (at 256 tokens, 65.8% of MATH-500 answers are cut off).
- In the runs above, not a single answer opened a thinking block (`<|think|>`).

## 2. Model card

| Item | Value |
|:--|:--|
| Architecture | Decoder-only Transformer, 30 layers · d_model 2,560. The first layer has a dense FFN (width 10,240), the other 29 layers are MoE |
| Attention | GQA 20Q / 4KV, head_dim 128, QK-Norm. Repeats **5 sliding-window(1,024) layers : 1 global layer** |
| Position | RoPE θ = 10,000 (local) / 1,000,000 (global) · context **8,192** (not extended) |
| MoE | **64 routed experts, top-4** (expert width 1,280) + **1 shared expert** (width 5,120, every token passes through it) |
| Router | Sigmoid router. Load balancing is mainly handled by a selection bias updated outside the gradient, assisted by a small per-sequence balance loss. The router stays in FP32 |
| Vocabulary | **SuperBPE 204,800** (a token can span several words → about 21% fewer tokens than a regular BPE of the same size on the pretraining mix). Embedding and output layer are not tied |
| Weights | BF16 39.1 GiB (a GPU with 48GB or more is recommended) |
| HF format | Custom architecture `Apex3ForCausalLM` (`trust_remote_code=True`). Logits and greedy outputs match the training code on transformers 4.53.0 · 4.57.6 · 5.20.2 · 5.21.0 (CPU, short test prompts) |

| Breakdown (computed from config.json, norms excluded) | Parameters |
|:--|--:|
| Attention (30 layers) | 471.9M |
| Dense FFN (1 layer) | 78.6M |
| Routed experts (29 × 64 × 3 × 2560 × 1280) | 18,245.2M |
| Shared experts (29 × 3 × 2560 × 5120) | 1,140.3M |
| Router | 4.8M |
| Input embedding / output layer | 524.3M / 524.3M |
| **Total** | **≈ 20.99B** |
| **Active per token** | **≈ 3.36B** (3.88B with the input embedding) |

## 3. Training

**Pretraining** (70.0B tokens · 12,268 optimizer steps)

| Stage | Tokens | Hardware | Period (2026, UTC) | LR | Precision |
|:--|:--|:--|:--|:--|:--|
| 1 | 0 → 4.0B | 1× GH200 | 10/6 – 10/9 | 2,000-step linear warmup → 4e-4 | BF16 |
| 2 | 4.0B → 59.0B | 2–3× GH200, DiLoCo | 10/9 – 10/24 | 4e-4 held | FP8 |
| 3 (decay) | 59.0B → 70.0B | 3× GH200, DiLoCo | 10/24 – 10/26 | 4e-4 → 0 linear | FP8 |

- Sequence length 8,192 tokens. The global batch grew from 2M to 8M tokens over the first 33B tokens.
- DiLoCo: workers exchange weight differences every 1B tokens, and the outer optimizer is Nesterov SGD (LR 0.7, momentum 0.9). One worker died just before the last sync of stage 3, so the last average used only 2 workers, and the final 1B span ran only about 2/3 of the planned tokens.
- Optimizer: **Muon** for weight matrices (momentum 0.95, Nesterov), AdamW for embedding · output layer · norms · router (β 0.9/0.95, ε 1e-8). Weight decay 0.1, grad clip 1.0, peak LR 4e-4.
- FP8: linear layers in attention · shared experts · dense layer run in tensor-wise FP8 (about half of the FLOPs). Routed experts · router · output layer stay in higher precision.
- Memory layout: FP32 master weights · gradient accumulation · optimizer state live in the GH200's CPU memory, and BF16 working weights stay on the GPU.
- Throughput: about 50% MFU per GPU by the logs.

**Post-training** (1× GH200)

| Stage | Data | Setup |
|:--|:--|:--|
| SFT v4 | 496,470 conversations · 0.958B tokens, packed into 8,192-token rows. About 70% keep thinking blocks (mostly up to 3,072 tokens, longer ones within 20% of reasoning conversations), about 30% converted to no-think format | 1 epoch, 64 rows × 1,811 steps, LR 2e-5, about 15 hours |
| DPO v3 | 3,608 preference pairs, all in no-think format. 1,626 on-policy pairs (SFT model answers scored by a verifier: correct ones chosen, wrong/truncated ones rejected) + 1,982 off-policy pairs (Dolci-Think-DPO with thinking removed, oasst2) | 2 epochs, 122 steps, LR 1e-5, length-normalized loss (β 5), SFT term 0.1 |
| RLVR v1 | **Code-only GRPO**. DeepCoder-Preview · TACO-verified prompts, scored by running tests in a network-isolated sandbox | 64 prompts × 8 samples × 120 steps, LR 2e-6, KL 0.02, up to 2,048 new tokens, temperature 1.0. Opening a thinking block gives reward −0.5 |

## 4. Datasets

**Pretraining stages 1–2** (0 → 59B)

| Area | Share | Sources |
|:--|--:|:--|
| Web | 40% | FineWeb-Edu, DCLM-baseline |
| Code | 35% | Stack-Edu, The Stack v2 (permissive), StarCoderData, StarCoder2 extras, SwallowCode-v2 |
| Math | 6% | FineMath, OpenWebMath, MegaMath (web), SwallowMath-v2 |
| Papers | 6% | peS2o |
| Educational PDFs | 5% | FinePDFs-Edu (English) |
| Medicine | 3% | PubMed / PMC Open Access (commercially usable part) |
| Textbooks | 2% | Cosmopedia v2 |
| Q&A | 2% | StackExchange |
| Encyclopedia / books | 1% | Wikipedia, PG-19 |

**Pretraining stage 3** (59B → 70B, decay)

| Area | Share |
|:--|:--|
| Code | 45% (Stack-Edu 20, SwallowCode-v2 20, general code 5) |
| Math | 25% (SwallowMath-v2 15, FineMath 10) |
| Instruction / reasoning | 10% (OpenMathReasoning, OpenCodeReasoning, OpenScienceReasoning-2, FLAN) |
| Textbooks | 5% |
| Top-quality web | 5% |
| Papers | 4% |
| Q&A | 3% |
| Educational PDFs | 3% |

- Code keeps only permissive licenses, with secrets · personal information removed. Documents overlapping 24 eval sets by 13-gram were dropped.
- Synthetic data: SwallowCode-v2 · SwallowMath-v2 (rewritten by Qwen3-235B-A22B), Cosmopedia v2 (Mixtral-8x7B-Instruct), reasoning sets (generated by DeepSeek-R1, QwQ-32B).

**SFT v4** (token share)

SYNTHETIC-1 33% · OpenMathReasoning 22% · OpenR1-Math 16% · OpenScienceReasoning-2 12% · AceReason-1.1-SFT code·math 8% · OpenCodeReasoning 5% · OpenThoughts3 3% · LIMO

- Most are math · code · science · general reasoning conversations, with almost no everyday chat or instruction-following data. The low IFEval score shows this.
- 1,599 SFT conversations overlapping the eval sets by 13-gram (0.3% of 503,204 before decontamination) were dropped.
- Rows whose source field named a GPT · Claude · Gemini · Llama · Orca · OpenMath-2 family generator were filtered out. However, the generators of every source were not checked one by one (e.g. LIMO).

**DPO prompts** (on-policy pairs): OpenR1-Math, DeepScaleR, DeepCoder, TACO-verified, Nemotron-RL instruction following, RLVR-GSM-MATH-IF, Dolci-Think-RL

## 5. Scoring

- Generation benchmarks put the problem in a chat turn, with `/no_think` as the only system message. Greedy decoding.
- Math is scored by a math grader on the final answer inside `\boxed{}`, and code by running the benchmark tests in a network-isolated sandbox.

| Benchmark | Method |
|:--|:--|
| HellaSwag · ARC · PIQA · WinoGrande · LAMBADA | lm-eval loglikelihood, no chat template. `acc_norm` is the answer's log-likelihood divided by its character count |
| WinoGrande | partial scoring (put each option into the blank and score the shared remainder) |
| LAMBADA | Correct only if every token of the last word is the greedy prediction. SuperBPE tokens can cross word boundaries, so **do not use this number to compare with models using other tokenizers** |
| gen_eval IFEval | Own implementation of the instruction checks, prompt-level. 520 items: 541 minus 21 that exceed the prompt length limit |
| gen_eval LiveCodeBench | A fixed 300 problems drawn from the DeepCoder-Preview eval split, out of 878 v5 problems that have tests (stdin · call-based). Neither the full benchmark nor the official harness |
| HumanEval(+) · MBPP(+) | EvalPlus 0.3.1, chat prompt, 768 new tokens |
| GSM8K · MATH-500 · IFEval | lm-eval 0.4.13, chat template, 256 / 2,048 new tokens (IFEval 1,280) |

- Decontamination: both pretraining and post-training data dropped documents overlapping the eval sets by 13-gram. This is only a lower bound, though, and FLAN in the decay stage may contain ARC · HellaSwag train splits.

## 6. Comparison with APEX-2

The evaluation setups differ, so treat this as a **rough comparison**. APEX-2 used vLLM greedy · chat template · prompt + answer ≤ 4,096 tokens ([BENCHMARK v3](BENCHMARK-v3.en.md)); APEX-3 uses the §1 setup above.

| | **APEX-3** | APEX-2 SFT |
|:--|--:|--:|
| Total / active parameters | **20.99B / 3.36B** | 3.87B / 1.45B |
| Pretraining tokens | 70.0B | **86.5B** |
| Tokenizer | SuperBPE 204,800 | Qwen3 151,936 |
| Context | **8,192** | 4,096 |
| Post-training | SFT → DPO → RLVR | SFT (DPO dropped) |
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

<sub>APEX-3's HumanEval/MBPP are EvalPlus (768 new tokens), GSM8K/MATH-500 are lm-eval (2,048 new tokens), and values in parentheses are from our own gen_eval (8,192). LiveCodeBench is left out of the table because the problem sets differ (APEX-3: fixed 300 v5 problems, APEX-2: 342 v5–v6 problems after 2024-08). LAMBADA is not compared because the tokenizers differ.</sub>

- APEX-3 is higher on math (GSM8K · MATH-500) and ARC, while APEX-2 is higher on code and IFEval.
- The IFEval gap is the largest. APEX-2 SFT stage 2 included 20% precise instruction-following data, but APEX-3 SFT v4 was mostly reasoning data with almost no instruction-following data (§4).
- In the APEX-3 code harness, 7.9–10.1% of answers were cut off at 768 new tokens. With the limit raised to 8,192 in gen_eval, HumanEval+ is 26.8 and MBPP+ is 43.4.

## 7. no-think mode

APEX-3 answers directly, with no thinking block. The tokenizer has `<|think|>` · `<|/think|>` tokens and 70% of the SFT data held long reasoning, but the released model was trained and evaluated without thinking only.

- **Why it was turned off**: the SFT model's thinking mode often failed to finish reasoning and looped up to the 8K limit (GSM8K 44%, MATH-500 76%, HumanEval+ 61%, IFEval 89%). No-think mode, on the other hand, scored higher on code · MATH-500 · IFEval. So DPO · RLVR were run in no-think only.
- **Format**: the system turn holds only `/no_think`. If no system message is given, the chat template inserts it automatically.

```
<|system|>/no_think<|end|><|user|>...<|end|><|assistant|>answer<|end|>
```

- If the user provides a system message, it is merged as `/no_think` + a blank line + the user text. This combination was not trained or evaluated, so the model may not follow the system prompt well.
- `apply_chat_template(..., no_think=False)` is a mode with no extra training or evaluation, so it is not recommended.
- Tool calling was not trained. The template can render tool definitions · results in the `apex3-chat-v1` format, but tool-use ability was neither trained nor measured.
- The template breaks special-token strings inside message bodies, so user text cannot forge control tokens.

## 8. Post-training log by stage

| Stage | What changed |
|:--|:--|
| SFT v4 | In no-think mode, **10.5%** of generation benchmark answers hit the 8,192 limit (repetition loops) |
| DPO v3 | Share hitting the limit 10.5% → **3.6%**, mean answer length halved |
| RLVR v1 (code) | About +1 point on MBPP+ · LiveCodeBench. In return, lm-eval MATH-500 (2,048 tokens) fell 28.2 → 25.6 and EvalPlus HumanEval+ 23.8 → 22.6. The rest is within noise |

- For APEX-2, off-policy DPO (220K pairs) made answers 2.3× longer and was dropped ([BENCHMARK v3 §7](BENCHMARK-v3.en.md#7-dpo--rlvr-log)). For APEX-3, mixing in on-policy pairs and marking wrong · truncated answers as rejected, the opposite happened: answers got shorter and loops decreased (the cause is a guess).

## 9. Limitations

- A small-budget model (3.36B active, 70B pretraining tokens). Knowledge is thin, and hallucinations are frequent in facts · names · numbers · citations.
- Instruction following is weak. It often misses constraints like "exactly three paragraphs" or "no commas" (IFEval prompt-level 13–17%).
- Code is at the simple-function level (HumanEval+ 22.6–26.8, MBPP+ 38.1–43.4). It cannot solve most real-world or competitive programming (LiveCodeBench 7.0).
- Math is school level. It solves about 1/3 of GSM8K and about 1/4 of MATH-500.
- English-centric (+ code · math). Other languages were not a training goal.
- 8,192-token context.
- Long answers sometimes fall into repetition loops (17.7% of gen_eval IFEval answers hit the 8,192 limit). Using a token limit together with a repetition penalty · stop conditions is recommended.
- SuperBPE tokens can cross word boundaries, so results can get worse when a prompt ends mid-word (code autocomplete, FIM). Token healing at serving time helps.
- No safety tuning or RLHF was done. Do not expect it to refuse harmful requests.
