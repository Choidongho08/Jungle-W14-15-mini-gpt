# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| TODO | TODO | TODO | Day별 브랜치(`kimtg-window`)에서 구현 → `kimtg`로 PR, Day마다 selfcheck 통과 후 머지 |

---

## 1. 전체 흐름

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- 문자열은 UTF-8 byte로 바꾼 뒤 byte 값 + 4를 token ID로 쓴다(0~3은 `<pad> <unk> <bos> <eos>`). BPE는 자주 붙어 나오는 ID 쌍을 260번부터 새 token으로 등록해 sequence를 줄인다.
- Dataset은 token 열을 길이 T 창으로 자르고, target은 input을 한 칸 민 것이다. 그래서 위치 t의 logits가 t+1번 token을 맞히는 문제가 B×T개 동시에 생긴다.
- 모델 안에서는 token embedding(무슨 token인지)과 position embedding(몇 번째인지)을 더해 (B, T, C)를 만들고, attention이 token 사이 정보를 섞고 FeedForward가 token별로 변환한다. 이 크기 (B, T, C)는 블록을 몇 개 지나도 유지된다.
- `out_head`가 C → V로 바꿔 각 위치의 다음 token 점수를 내고, cross entropy로 학습하거나 마지막 위치의 argmax를 이어 붙여 생성한다.
- 분류에서는 `out_head`만 C → 2로 바꾸고, causal이라 문장 전체를 본 유일한 위치인 마지막 non-pad token의 출력을 쓴다.

`python tools/selfcheck.py --day 7 --trace` 결과 (SMOKE_CONFIG, batch=2, seq_len=8):

```text
input ids (2, 8) -> tok_emb (2, 8, 64) + pos_emb (8, 64) -> tok+pos (2, 8, 64)
-> trf_blocks[0] (2, 8, 64) -> trf_blocks[1] (2, 8, 64) -> final_norm (2, 8, 64)
-> out_head(logits) (2, 8, 300)        파라미터 수: 140,160
```

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍을 세는 dict.
- `merge_pair`: 왼쪽부터 훑다가 매칭되면 `new_id`를 넣고 **두 칸** 건너뛴다. 그래서 `[5,5,5]`에 `(5,5)`를 적용하면 `[99, 5]`로 겹치지 않게 치환된다. 입력 리스트를 수정하지 않고 새 리스트를 반환한다.
- `train`: 최빈 쌍을 `max(counts, key=lambda p: (counts[p], -p[0], -p[1]))`로 고른다. 빈도가 같을 때 ID가 작은 쌍을 고르는 규칙이 있어야 제공 vocabulary와 똑같은 merge 순서가 나온다. 최고 빈도가 2 미만이거나 쌍이 없으면 멈춘다. 새 ID는 `len(id_to_token)`이라 260, 261…로 늘고, `encode`는 k번째 merge를 `260 + k`로 다시 적용하므로 `id_to_token`·`token_to_id`·`merges` 세 곳을 같은 순서로 갱신해야 한다.
- 검증: Smoke 5천 자로 직접 학습한 merges가 제공된 `nsmc_bpe_vocab_smoke.json`의 merges와 **완전히 일치(True)**. `"이 영화는 정말 좋았다! ㅋㅋ English 123"`은 50 byte → 33 token으로 줄고 decode 후 원문과 같다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 시작 위치를 `range(0, len(token_ids) - max_length, stride)`로 잡았다. target에 `start + max_length` 위치 token이 하나 더 필요하므로 `- max_length`까지만 돈다(`- max_length + 1`로 하면 마지막 target이 한 칸 짧아진다).
- input은 `[i : i+T]`, target은 `[i+1 : i+1+T]`. Smoke/Light 학습은 `stride = context_length`로 겹치지 않게 잘랐다.
- embedding 덧셈은 `tok_emb(in_idx)` (B, T, C) + `pos_emb(arange(T))` (T, C)의 브로드캐스팅. 위치 인덱스는 `device=in_idx.device`로 만들어야 MPS/GPU에서 device 불일치가 안 난다.

### 2.3 Attention (single-head, causal multi-head)

- `scaled_dot_product_attention`: `queries @ keys.transpose(-2, -1)`처럼 **마지막 두 축**만 써서, 같은 함수를 (B, T, D)와 (B, H, T, D) 모두에 쓸 수 있게 했다. mask가 True인 칸을 softmax 전에 `-inf`로 채우고, `sqrt(D)`로 나눈 뒤 마지막 축 softmax. 반환하는 `attn_weights`는 dropout 전 값, 가중합에는 dropout 적용 값을 쓴다.
- `MultiHeadAttention.forward`: (B, T, d_out)을 **`view(B, T, H, D)` 후 `transpose(1, 2)`** 해서 (B, H, T, D)로 만든다. 곧바로 `view(B, H, T, D)`를 하면 shape는 맞지만 token과 head가 섞인다. 합칠 때는 `transpose(1, 2).contiguous().view(B, T, d_out)` — transpose 뒤 메모리가 연속이 아니라 `contiguous()` 없이 view하면 RuntimeError.
- mask는 `self.mask.bool()[:T, :T]`로 입력 길이에 맞춰 자른다. 대각선은 가리지 않는다(`diagonal=1`), 자기 자신까지 못 보면 첫 위치 행이 전부 `-inf`가 되어 NaN이 된다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm: 마지막 차원(feature) 기준 `mean`, `var(unbiased=False)`. `nn.LayerNorm`과 값이 맞으려면 편향 분산이어야 한다.
- FeedForward: `Linear(C, 4C) → GELU → Linear(4C, C)`. GELU가 빠지면 두 Linear가 하나의 선형 변환으로 합쳐진다.
- TransformerBlock: pre-LN. `x + drop(att(norm1(x)))`, 그다음 `x + drop(ff(norm2(x)))`. 경로에 들어가기 직전 x를 shortcut으로 보관해야 한다.
- GPTModel: tok+pos → drop_emb → trf_blocks → final_norm → out_head. softmax는 하지 않는다(loss가 logits를 받음).
- `calc_loss_batch`: logits (B, T, V)를 `flatten(0, 1)`로 (B·T, V), target을 (B·T,)로 펴서 `cross_entropy`.
- `generate_text_simple`: 매 step `idx[:, -context_size:]`로 잘라 넣고(position embedding 범위 초과 방지), 마지막 위치 logits의 argmax를 `keepdim=True`로 (B, 1) 유지해 이어 붙인다. `torch.no_grad()` 안에서 실행.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- `prepare_for_classification`: 전체 동결 → `out_head = Linear(out_head.in_features, 2)` → 마지막 TransformerBlock과 final_norm만 `requires_grad=True`. Light backbone 기준 학습 parameter 198,402 / 전체 532,482.
- `last_token_logits`: `num_real = (input != pad).sum(-1)`, `last = (num_real - 1).clamp(min=0)`, `logits[arange(B), last]`. padding이 오른쪽에만 붙는다는 전제에서 "non-pad 개수 − 1"이 마지막 유효 위치다. 전부 pad인 샘플은 clamp로 위치 0. 교재의 `[:, -1, :]`는 pad 위치를 읽어서 같은 문장이라도 padding 길이에 따라 결과가 바뀐다.

---

## 3. 검증 결과

실행 환경: macOS arm64 (Apple Silicon), PyTorch 2.15.0, device = MPS. 측정 스크립트는 노트북 Day 7·8 셀과 같은 설정(seed 42, 제공 config)으로 실행했다.

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (2.89s)
- 초기 loss와 `ln(vocab_size)` 비교: **5.8946 vs 5.7038** (SMOKE_CONFIG, 무작위 input/target 4×32). 학습 전에는 모든 token에 비슷한 확률을 주므로 −ln(1/V)에 가깝다. Light 첫 평가도 train 7.094 vs ln(1000)=6.908.
- causal mask 확인:
  - `MultiHeadAttention(d_in=8, d_out=8, num_heads=2)`, T=5. `causal_mask=True`일 때 head 0의 상삼각 합 = **0.0**, 첫 행 `[1, 0, 0, 0, 0]`. `causal_mask=False`일 때 상삼각 합 = 2.001 (첫 행 `[0.031, 0.126, 0.422, 0.145, 0.276]`). 마지막 행은 두 경우가 같다(원래 모든 위치를 보므로).
  - 미래 token 변경 실험: 입력 8개 중 5번부터 바꾸면 0~4번 출력은 동일(**True**), 5번 이후는 달라짐(False). GPTModel 전체에서도 10번 이후 token을 바꿨을 때 0~9번 logits 동일(**True**).
- tiny-batch overfit: 초기 loss **5.8503 → 최종 loss 0.0030 (200 step)**, 무작위 2×8 batch 하나, AdamW lr 3e-3. 계산 graph가 끝까지 연결되어 gradient가 흐른다는 것을 확인한다(일반화 여부는 확인하지 못함).

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 완료. BPE 직접 학습(5천 자), train 270 / val 55 sample | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | 완료. 제공 vocab, 10만 자, train 1,282 / val 128 sample | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | — | — | 미실행. vocab 3000 BPE 학습(140만 자)부터 해야 해서 이번 제출 범위에서 제외 | — | — |

- 실행 환경: 로컬 Mac (Apple Silicon, MPS). Smoke 학습 6초, Light 학습 15초.
- loss curve:
  - Smoke: ![smoke loss](report/loss_smoke.png)
  - Light: ![light loss](report/loss_light.png)
- 완료한 가장 큰 규모(Light)의 생성 예시 (prompt `"이 영화는"`, 40 token):
  - greedy: `이 영화는건가 있는 ㅇ� 정말 개도 아쉬이 없는거지않는 OOO�이 있는 OOO�이 없는건 정말`
  - temperature 1.0, top-k 20: `이 영화는는건이런�도 다가 6년도 대한것지스. '가영화... 개도 아쉬끀여이거영화의 시지않는`
  - 관찰: 1 epoch 후에는 `이는이는이는…` 반복, 5 epoch 후에는 `정말`, `ㅋㅋ`, `없는`, `영화` 같은 리뷰 어휘가 나온다. `�`는 byte-level token 경계에서 한글 3 byte 중 일부만 생성되어 UTF-8로 decode되지 않는 경우다. Smoke(5천 자, 67 step)는 대부분 `�`로, 아직 한글 byte 조합을 배우지 못했다.
- 감성 분류 실행 조건: Light 사전 학습 backbone, train 4,000 / val 1,000개 (`nsmc_sentiment_*.jsonl` 앞부분), max_length 64(= context_length), batch 16, AdamW lr 5e-4, 2 epoch.
- 감성 분류 결과:
  - loss: train 0.698 → 0.637, val 0.764 → 0.692
  - 정확도: 학습 전 val 47.6% → 학습 후 val 전체 1,000개 **56.5%** (val의 긍정 비율 47.5%, 즉 다수 class 찍기 52.5%보다 약간 높음). epoch별 부분 평가(5 batch)는 train 53.75%→63.75%, val 57.19%→55.62%.
  - 예측 예시: `이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!` 정답 긍정 / 예측 긍정, `개재미없다. 감독의 연출력의 한계` 정답 부정 / 예측 긍정, `블랙 코미디가 싫어요.` 정답 부정 / 예측 긍정, `귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..` 정답 긍정 / 예측 부정.
  - 해석: backbone이 10만 자·66만 parameter로 작고 마지막 block만 학습해서 "재미없다/싫어요" 같은 부정 표현을 아직 구분하지 못하고 긍정 쪽으로 치우친다. 목표는 정확도가 아니라 out_head 교체 + 마지막 non-pad 위치 분류 흐름이 끝까지 동작하는지 확인하는 것이다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (selfcheck 6 errors) | `python tools/selfcheck.py --all` | 테스트 수집 단계에서 import 실패 | base conda 환경의 python으로 실행 | `gpt-lab` 환경 python으로 실행 → 84 passed |
| `RuntimeError: Passed CPU tensor to MPS op` | 측정 스크립트에서 `model(torch.randint(0, V, (1, 16)))` | model은 MPS, 입력은 CPU | 검증용 입력을 `device=DEV` 없이 생성 | 입력을 같은 device로 생성 → GPT 미래 token 실험 True. `GPTModel.forward`의 `arange(..., device=in_idx.device)`가 같은 이유로 필요 |
| TODO(작성자) | | | | |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 2~6장 | Dataset, attention, GPTModel, 분류 미세 튜닝 구조 | docstring의 shape 표대로 구현 | Day별 `selfcheck --day N` |
| HINTS.md | TODO(작성자: 사용한 단계) | | |
| AI (Claude Code) | 실험 스크립트 작성·실행(Smoke/Light/분류 수치 측정)과 REPORT 초안 정리 | 노트북 셀과 같은 설정을 스크립트로 옮김 | 수치는 모두 실제 실행 로그에서 옮김, selfcheck 84 passed 확인 |

---

## 7. 회고

- 이해한 개념:
  - GPT 학습은 "한 칸 민 target"을 맞히는 것이 전부이고, 생성은 그 예측을 하나씩 이어 붙이는 반복이다.
  - causal mask 덕분에 위치 i는 0..i만 보므로, 한 번의 forward로 T개의 next-token 문제를 동시에 학습할 수 있고, 분류에는 마지막 non-pad 위치가 문장 전체 요약이 된다.
  - multi-head는 `view → transpose`로 feature를 head별로 나누는 것이지 데이터를 복제하는 게 아니며, 축 순서를 틀리면 shape는 맞아도 값이 섞인다.
- 남은 질문:
  - byte-level BPE에서 생성 중 깨진 UTF-8(`�`)을 줄이려면 sampling 단계에서 유효한 byte 조합만 허용해야 하는가, 아니면 vocab을 키우면 자연히 줄어드는가?
  - 분류에서 마지막 block만 풀었을 때와 전체를 풀었을 때 정확도 차이는 얼마나 될까?
- 다시 구현할 때 확인할 것:
  - head 분리 시 `view(B, T, H, D).transpose(1, 2)` 순서, 결합 시 `contiguous()`.
  - Dataset 루프 범위(`len - max_length`)와 target 길이.
  - 모든 새 tensor(`arange`, 검증 입력)를 모델과 같은 device에 만들기.
  - 학습 전 loss ≈ ln(V), tiny-batch overfit을 먼저 확인하고 큰 규모 실행.
