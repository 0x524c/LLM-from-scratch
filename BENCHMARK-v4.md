[![한국어](https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-0969DA?style=flat-square)](BENCHMARK-v4.md) [![English](https://img.shields.io/badge/English-8B949E?style=flat-square)](BENCHMARK-v4.en.md) [![日本語](https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-8B949E?style=flat-square)](BENCHMARK-v4.ja.md)

[← README](README.md)

---

# 📊 BENCHMARK v4 · APEX-3 (MoE 21B · 활성 3.36B)

> APEX-2와는 다른 계열입니다. 토크나이저(SuperBPE 204,800)부터 새로 학습했고, 코드는 이 저장소의 [`apex3/`](apex3/)에 있습니다. 생각 모드 없이 바로 답하는 **no-think 전용** 모델로 공개했습니다.

| | |
|:--|:--|
| 🆕 **최종** | SFT v4 → DPO v3 → RLVR v1 · 사전학습 종료 2026-10-26 |
| 📦 **모델** | APEX-3 · Decoder-only MoE · 총 **20.99B** (토큰당 활성 **3.36B**, 입력 임베딩 포함 3.88B) |
| 🤗 **공개** | [huggingface.co/YOON1v/Apex-3](https://huggingface.co/YOON1v/Apex-3) — `transformers` 4.53 이상 (`trust_remote_code=True`), vLLM·SGLang은 아직 미지원 |
| 🧱 **중간 체크포인트** | [huggingface.co/YOON1v/Apex-3-59B-stable](https://huggingface.co/YOON1v/Apex-3-59B-stable) — decay 직전(59B 토큰) 학습 상태 원본, 이어서 사전학습·연구용 (추론용 아님) |
| 🧪 **평가** | loglikelihood 6종 · 생성 6종 (자체 gen_eval) · 표준 하네스 (EvalPlus · lm-eval) |
| ✅ **결론** | Pretrain 70.0B → SFT → DPO → RLVR(코드) 완료. 생각 모드는 루프 문제로 끄고 공개 (§7) |

### 목차

1. [한눈에 보기](#1-한눈에-보기)
2. [모델 카드](#2-모델-카드)
3. [학습 과정](#3-학습-과정)
4. [데이터셋](#4-데이터셋)
5. [채점 방법](#5-채점-방법)
6. [APEX-2와 비교](#6-apex-2와-비교)
7. [no-think 모드](#7-no-think-모드)
8. [후속학습 단계별 기록](#8-후속학습-단계별-기록)
9. [한계](#9-한계)

---

## 1. 한눈에 보기

모두 최종 체크포인트를 BF16으로 직접 측정했고, 각 숫자는 1회 실행값입니다. 후속학습 설정(DPO·RLVR LR, 데이터)을 고르면서 이 벤치마크 일부를 봤기 때문에, 손대지 않은 테스트 점수가 아니라 **개발용 점수**로 봐 주세요. MMLU는 측정하지 않았습니다.

**loglikelihood** (0-shot, 전체 평가셋, 채팅 템플릿 없음, lm-eval 0.4.13)

| 벤치마크 | 문항 | acc | acc_norm |
|:--|--:|--:|--:|
| HellaSwag | 10,042 | 44.5 | **58.9** |
| ARC-Challenge | 1,172 | 39.2 | **42.4** |
| ARC-Easy | 2,376 | **73.3** | 71.9 |
| PIQA | 1,838 | 73.7 | **74.5** |
| WinoGrande | 1,267 | **60.5** | — |
| LAMBADA (OpenAI) | 5,153 | **55.0** (perplexity 12.0) | — |

**생성** (자체 gen_eval · `/no_think` 시스템 메시지 · greedy · 새 토큰 최대 8,192)

| 벤치마크 | 문항 | 점수 | 8,192 한도에 걸린 비율 |
|:--|--:|--:|--:|
| GSM8K | 1,319 | **35.6** pass@1 | 0.2% |
| MATH-500 | 500 | **28.4** pass@1 | 3.0% |
| HumanEval+ | 164 | **26.8** pass@1 | 1.2% |
| MBPP+ | 378 | **43.4** pass@1 | 0.0% |
| IFEval | 520 | 12.9 prompt-level | 17.7% |
| LiveCodeBench v5 (300문제) | 300 | 7.0 pass@1 | 0.0% |

**표준 하네스** (EvalPlus 0.3.1 · lm-eval 0.4.13 · `/no_think` · greedy · 0-shot)

| 벤치마크 | 점수 | 새 토큰 한도 | 한도에 걸린 비율 |
|:--|--:|--:|--:|
| HumanEval (base 테스트) | 28.0 pass@1 | 768 | 7.9% |
| HumanEval+ | 22.6 pass@1 | 768 | 7.9% |
| MBPP (base 테스트) | 45.0 pass@1 | 768 | 10.1% |
| MBPP+ | 38.1 pass@1 | 768 | 10.1% |
| GSM8K CoT 0-shot (flexible extract) | 34.4 | 256 | 13.9% |
| GSM8K CoT 0-shot (flexible extract) | **35.3** | 2,048 | 0.3% |
| MATH-500 0-shot (math_verify) | 18.2 | 256 | 65.8% |
| MATH-500 0-shot (math_verify) | **25.6** | 2,048 | 3.6% |
| IFEval prompt strict / instruction strict (541문항) | 16.6 / 29.1 | 1,280 | 23.3% |
| IFEval prompt loose / instruction loose (541문항) | 18.1 / 30.8 | 1,280 | 23.3% |

- 하네스마다 답 추출과 생성 한도가 달라 같은 벤치마크도 점수가 다릅니다. 한도가 짧은 행은 "한도에 걸린 비율"을 같이 봐 주세요 (MATH-500 256 토큰은 65.8%가 잘림).
- 위 실행에서 생각 블록(`<|think|>`)을 연 답은 하나도 없었습니다.

## 2. 모델 카드

| 항목 | 값 |
|:--|:--|
| 구조 | Decoder-only Transformer, 30층 · d_model 2,560. 첫 1층은 dense FFN(폭 10,240), 나머지 29층은 MoE |
| 어텐션 | GQA 20Q / 4KV, head_dim 128, QK-Norm. **sliding window(1,024) 5층 : global 1층** 반복 |
| 위치 | RoPE θ = 10,000 (local) / 1,000,000 (global) · 컨텍스트 **8,192** (확장하지 않음) |
| MoE | 라우팅 expert **64개 top-4** (expert 폭 1,280) + **공유 expert 1개** (폭 5,120, 모든 토큰 통과) |
| 라우터 | sigmoid 라우터. 부하 균형은 gradient 밖에서 갱신하는 선택 bias가 주로 맡고, 작은 시퀀스 단위 balance loss가 보조. 라우터는 FP32 유지 |
| 어휘 | **SuperBPE 204,800** (토큰이 여러 단어에 걸칠 수 있음 → 사전학습 믹스 기준 같은 크기 일반 BPE보다 토큰 약 21% 적음). 임베딩–출력층 tie 안 함 |
| 가중치 | BF16 39.1 GiB (48GB 이상 GPU 권장) |
| HF 형식 | 자체 아키텍처 `Apex3ForCausalLM` (`trust_remote_code=True`). transformers 4.53.0 · 4.57.6 · 5.20.2 · 5.21.0에서 학습 코드와 logits · greedy 결과 일치 확인 (CPU, 짧은 테스트 프롬프트) |

| 구성 (config.json 기준 계산, norm 제외) | 파라미터 |
|:--|--:|
| 어텐션 (30층) | 471.9M |
| dense FFN (1층) | 78.6M |
| 라우팅 expert (29 × 64 × 3 × 2560 × 1280) | 18,245.2M |
| 공유 expert (29 × 3 × 2560 × 5120) | 1,140.3M |
| 라우터 | 4.8M |
| 입력 임베딩 / 출력층 | 524.3M / 524.3M |
| **총** | **≈ 20.99B** |
| **토큰당 활성** | **≈ 3.36B** (입력 임베딩 포함 3.88B) |

## 3. 학습 과정

**사전학습** (70.0B 토큰 · 12,268 optimizer step)

| 단계 | 토큰 | 하드웨어 | 기간 (2026, UTC) | LR | 정밀도 |
|:--|:--|:--|:--|:--|:--|
| 1 | 0 → 4.0B | GH200 1장 | 10/6 – 10/9 | 2,000 step 선형 warmup → 4e-4 | BF16 |
| 2 | 4.0B → 59.0B | GH200 2–3장, DiLoCo | 10/9 – 10/24 | 4e-4 고정 | FP8 |
| 3 (decay) | 59.0B → 70.0B | GH200 3장, DiLoCo | 10/24 – 10/26 | 4e-4 → 0 선형 | FP8 |

- 시퀀스 8,192 토큰. global batch는 처음 33B 토큰 동안 2M → 8M 토큰으로 늘렸습니다.
- DiLoCo: 1B 토큰마다 워커끼리 가중치 차이를 교환, outer optimizer는 Nesterov SGD (LR 0.7, momentum 0.9). 3단계 마지막 동기화 직전에 워커 1대가 죽어서 마지막 평균은 2대만으로 했고, 마지막 1B 구간은 계획 토큰의 약 2/3만 돌았습니다.
- Optimizer: 가중치 행렬은 **Muon** (momentum 0.95, Nesterov), 임베딩 · 출력층 · norm · 라우터는 AdamW (β 0.9/0.95, ε 1e-8). weight decay 0.1, grad clip 1.0, peak LR 4e-4.
- FP8: 어텐션 · 공유 expert · dense 층 linear를 tensor-wise FP8로 (FLOPs의 약 절반). 라우팅 expert · 라우터 · 출력층은 더 높은 정밀도 유지.
- 메모리 배치: FP32 master 가중치 · gradient 누적 · optimizer state는 GH200의 CPU 메모리에, BF16 작업 가중치는 GPU에 둡니다.
- 처리량: 로그 기준 GPU당 MFU 약 50%.

**후속학습** (GH200 1장)

| 단계 | 데이터 | 설정 |
|:--|:--|:--|
| SFT v4 | 496,470 대화 · 0.958B 토큰, 8,192 토큰 행으로 packing. 약 70%는 생각 블록 유지(3,072 토큰 이하 위주, 더 긴 것은 추론 대화의 20% 이내), 약 30%는 no-think 형식으로 변환 | 1 epoch, 64행 × 1,811 step, LR 2e-5, 약 15시간 |
| DPO v3 | 선호쌍 3,608개, 전부 no-think 형식. on-policy 1,626쌍 (SFT 모델 답을 검증기로 채점, 정답 chosen · 오답/잘린 답 rejected) + off-policy 1,982쌍 (생각을 뺀 Dolci-Think-DPO, oasst2) | 2 epoch, 122 step, LR 1e-5, 길이 정규화 loss (β 5), SFT 항 0.1 |
| RLVR v1 | **코드 전용 GRPO**. DeepCoder-Preview · TACO-verified 프롬프트, 네트워크 차단 샌드박스에서 테스트 실행으로 채점 | 64 프롬프트 × 8 샘플 × 120 step, LR 2e-6, KL 0.02, 새 토큰 최대 2,048, temperature 1.0. 생각 블록을 열면 보상 −0.5 |

## 4. 데이터셋

**사전학습 1–2단계** (0 → 59B)

| 분야 | 비중 | 소스 |
|:--|--:|:--|
| 웹 | 40% | FineWeb-Edu, DCLM-baseline |
| 코드 | 35% | Stack-Edu, The Stack v2 (permissive), StarCoderData, StarCoder2 extras, SwallowCode-v2 |
| 수학 | 6% | FineMath, OpenWebMath, MegaMath (web), SwallowMath-v2 |
| 논문 | 6% | peS2o |
| 교육용 PDF | 5% | FinePDFs-Edu (영어) |
| 의학 | 3% | PubMed / PMC Open Access (상업 이용 가능 부분) |
| 교과서 | 2% | Cosmopedia v2 |
| Q&A | 2% | StackExchange |
| 백과 / 책 | 1% | Wikipedia, PG-19 |

**사전학습 3단계** (59B → 70B, decay)

| 분야 | 비중 |
|:--|:--|
| 코드 | 45% (Stack-Edu 20, SwallowCode-v2 20, 일반 코드 5) |
| 수학 | 25% (SwallowMath-v2 15, FineMath 10) |
| 지시 / 추론 | 10% (OpenMathReasoning, OpenCodeReasoning, OpenScienceReasoning-2, FLAN) |
| 교과서 | 5% |
| 최상위 품질 웹 | 5% |
| 논문 | 4% |
| Q&A | 3% |
| 교육용 PDF | 3% |

- 코드는 permissive 라이선스만 남기고, 비밀키 · 개인정보를 제거했습니다. 평가셋 24종과 13-gram으로 겹치는 문서는 뺐습니다.
- 합성 데이터: SwallowCode-v2 · SwallowMath-v2 (Qwen3-235B-A22B 재작성), Cosmopedia v2 (Mixtral-8x7B-Instruct), 추론셋 (DeepSeek-R1, QwQ-32B 생성).

**SFT v4** (토큰 비중)

SYNTHETIC-1 33% · OpenMathReasoning 22% · OpenR1-Math 16% · OpenScienceReasoning-2 12% · AceReason-1.1-SFT 코드·수학 8% · OpenCodeReasoning 5% · OpenThoughts3 3% · LIMO

- 수학 · 코드 · 과학 · 일반 추론 대화가 대부분이고, 일상 대화나 지시 수행 데이터는 거의 없습니다. IFEval 점수가 낮은 것도 여기서 보입니다.
- 평가셋과 13-gram으로 겹치는 SFT 대화 1,599개(오염 제거 전 503,204개 중 0.3%)를 뺐습니다.
- 출처 필드에 GPT · Claude · Gemini · Llama · Orca · OpenMath-2 계열 생성기가 적힌 행은 걸렀습니다. 다만 모든 소스의 생성기를 하나씩 확인하지는 않았습니다 (예: LIMO).

**DPO 프롬프트** (on-policy 쌍): OpenR1-Math, DeepScaleR, DeepCoder, TACO-verified, Nemotron-RL instruction following, RLVR-GSM-MATH-IF, Dolci-Think-RL

## 5. 채점 방법

- 생성 벤치마크는 채팅 턴에 문제를 넣고, 시스템 메시지는 `/no_think`만 둡니다. greedy 디코딩.
- 수학은 `\boxed{}` 안 최종 답을 수학 채점기로, 코드는 네트워크 차단 샌드박스에서 벤치마크 테스트를 실행해 채점했습니다.

| 벤치마크 | 방식 |
|:--|:--|
| HellaSwag · ARC · PIQA · WinoGrande · LAMBADA | lm-eval loglikelihood, 채팅 템플릿 없음. `acc_norm`은 답의 log-likelihood를 글자 수로 나눈 값 |
| WinoGrande | partial scoring (각 보기를 빈칸에 넣고 공통 뒷부분을 채점) |
| LAMBADA | 마지막 단어의 모든 토큰이 greedy 예측일 때만 정답. SuperBPE 토큰은 단어 경계를 넘을 수 있어 **다른 토크나이저 모델과 비교하는 숫자로는 쓰지 말 것** |
| gen_eval IFEval | 자체 구현 지시 검사, prompt-level. 541문항 중 프롬프트 길이 한도를 넘는 21개를 빼고 520문항 |
| gen_eval LiveCodeBench | v5에서 테스트가 있는 878문제 중 DeepCoder-Preview 평가 split에서 뽑은 고정 300문제 (stdin · call-based). 전체 벤치마크도, 공식 하네스도 아님 |
| HumanEval(+) · MBPP(+) | EvalPlus 0.3.1, 채팅 프롬프트, 새 토큰 768 |
| GSM8K · MATH-500 · IFEval | lm-eval 0.4.13, 채팅 템플릿, 새 토큰 256 / 2,048 (IFEval 1,280) |

- 오염 제거: 사전학습 · 후속학습 데이터 모두 평가셋과 13-gram으로 겹치는 문서를 뺐습니다. 다만 이건 하한일 뿐이고, decay 단계의 FLAN에는 ARC · HellaSwag 학습 split이 들어 있을 수 있습니다.

## 6. APEX-2와 비교

평가 방식이 서로 달라 **대략적인 비교**로만 봐 주세요. APEX-2는 vLLM greedy · 채팅 템플릿 · 프롬프트+답 ≤ 4,096 토큰([BENCHMARK v3](BENCHMARK-v3.md)), APEX-3는 위 §1 방식입니다.

| | **APEX-3** | APEX-2 SFT |
|:--|--:|--:|
| 총 / 활성 파라미터 | **20.99B / 3.36B** | 3.87B / 1.45B |
| 사전학습 토큰 | 70.0B | **86.5B** |
| 토크나이저 | SuperBPE 204,800 | Qwen3 151,936 |
| 컨텍스트 | **8,192** | 4,096 |
| 후속학습 | SFT → DPO → RLVR | SFT (DPO 폐기) |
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

<sub>APEX-3의 HumanEval/MBPP는 EvalPlus(새 토큰 768), GSM8K/MATH-500은 lm-eval(새 토큰 2,048), 괄호는 자체 gen_eval(8,192) 값입니다. LiveCodeBench는 문제 집합이 달라(APEX-3: v5 고정 300문제, APEX-2: v5–v6 2024-08 이후 342문제) 표에서 뺐습니다. LAMBADA는 토크나이저가 달라 비교하지 않습니다.</sub>

- 수학(GSM8K · MATH-500)과 ARC는 APEX-3가 높고, 코드와 IFEval은 APEX-2가 높습니다.
- IFEval 차이가 가장 큽니다. APEX-2 SFT 2단계에는 정밀 지시 수행 데이터가 20% 들어갔지만, APEX-3 SFT v4는 추론 데이터 위주라 지시 수행 데이터가 거의 없었습니다 (§4).
- APEX-3 코드 하네스는 새 토큰 768에서 7.9~10.1%가 잘렸습니다. 한도를 8,192로 늘린 gen_eval에서는 HumanEval+ 26.8 · MBPP+ 43.4입니다.

## 7. no-think 모드

APEX-3는 생각 블록 없이 바로 답합니다. 토크나이저에 `<|think|>` · `<|/think|>` 토큰이 있고 SFT 데이터 70%가 긴 추론을 담고 있었지만, 공개 모델은 생각 없이만 학습 · 평가했습니다.

- **왜 껐나**: SFT 모델의 생각 모드가 추론을 끝내지 못하고 8K 한도까지 루프를 도는 경우가 많았습니다 (GSM8K 44%, MATH-500 76%, HumanEval+ 61%, IFEval 89%). 반면 no-think 모드가 코드 · MATH-500 · IFEval에서 점수가 더 높았습니다. 그래서 DPO · RLVR은 no-think로만 돌렸습니다.
- **형식**: 시스템 턴에 `/no_think`만 둡니다. 시스템 메시지를 안 주면 채팅 템플릿이 자동으로 넣습니다.

```
<|system|>/no_think<|end|><|user|>...<|end|><|assistant|>answer<|end|>
```

- 사용자가 시스템 메시지를 직접 주면 `/no_think` + 빈 줄 + 사용자 텍스트로 합칩니다. 이 조합은 학습 · 평가하지 않았으니 시스템 프롬프트를 잘 따르지 않을 수 있습니다.
- `apply_chat_template(..., no_think=False)`는 추가 학습도 평가도 안 한 모드라 권장하지 않습니다.
- 도구 호출은 학습하지 않았습니다. 템플릿이 `apex3-chat-v1` 형식으로 도구 정의 · 결과를 렌더링할 수는 있지만, 도구 사용 능력은 학습 · 측정하지 않았습니다.
- 템플릿은 메시지 본문 안의 특수 토큰 문자열을 깨뜨려서, 사용자 텍스트로 제어 토큰을 위조할 수 없습니다.

## 8. 후속학습 단계별 기록

| 단계 | 바뀐 것 |
|:--|:--|
| SFT v4 | no-think 모드에서 생성 벤치마크 답의 **10.5%**가 8,192 한도에 걸림 (반복 루프) |
| DPO v3 | 한도에 걸린 비율 10.5% → **3.6%**, 평균 답 길이 절반 |
| RLVR v1 (코드) | MBPP+ · LiveCodeBench 약 +1점. 대신 lm-eval MATH-500 (2,048 토큰) 28.2 → 25.6, EvalPlus HumanEval+ 23.8 → 22.6로 하락. 나머지는 노이즈 범위 |

- APEX-2 때는 off-policy DPO(22만 쌍)가 답을 2.3배 길게 만들어 폐기했습니다 ([BENCHMARK v3 §7](BENCHMARK-v3.md#7-dpo--rlvr-기록)). APEX-3에서는 on-policy 쌍을 섞고 오답 · 잘린 답을 rejected로 뒀고, 반대로 답이 짧아지고 루프가 줄었습니다 (원인은 추정).

## 9. 한계

- 작은 예산 모델입니다 (활성 3.36B, 사전학습 70B 토큰). 지식이 부족하고 사실 · 이름 · 숫자 · 인용에서 환각이 잦습니다.
- 지시 수행이 약합니다. "정확히 세 문단", "쉼표 없이" 같은 제약을 자주 놓칩니다 (IFEval prompt-level 13–17%).
- 코드는 간단한 함수 수준입니다 (HumanEval+ 22.6–26.8, MBPP+ 38.1–43.4). 실전 · 경쟁 프로그래밍은 대부분 못 풉니다 (LiveCodeBench 7.0).
- 수학은 학교 수준입니다. GSM8K 약 1/3, MATH-500 약 1/4을 풉니다.
- 영어 중심 (+ 코드 · 수학). 다른 언어는 학습 목표가 아니었습니다.
- 컨텍스트 8,192 토큰.
- 긴 답이 반복 루프에 빠질 때가 있습니다 (gen_eval IFEval 답의 17.7%가 8,192 한도에 걸림). 토큰 한도와 반복 패널티 · 정지 조건을 같이 쓰는 걸 권장합니다.
- SuperBPE 토큰이 단어 경계를 넘을 수 있어서, 프롬프트가 단어 중간에서 끝나면(코드 자동완성, FIM) 결과가 나빠질 수 있습니다. 서빙 시 token healing이 도움이 됩니다.
- 안전성 튜닝 · RLHF를 하지 않았습니다. 유해한 요청을 거절할 거라고 기대하면 안 됩니다.
