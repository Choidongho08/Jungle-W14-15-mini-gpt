## [day1] LLM·GPT 기본 개념 (교재 1장 1.1~1.8)

**핵심 질문**: LLM 뭘 어떻게 학습? GPT 어떤 구조로 token 하나씩 만듦?

### 책
- AI ⊃ ML ⊃ 딥러닝 ⊃ LLM. LLM = 텍스트로 **다음 token 예측** 학습한 거대 신경망.
- 단계: **사전학습**(라벨 없는 대량 텍스트) → **미세튜닝**(지시 튜닝 / 분류 튜닝).
- 트랜스포머 = 인코더+디코더. BERT = 인코더(빈칸 맞히기), GPT = 디코더(다음 단어).
- GPT = 디코더 블록 쌓음 + 자기회귀 생성. 규모 커지면 안 가르친 능력 생김(창발).
- 계획: 1단계 구현(데이터·attention·구조) → 2단계 사전학습 → 3단계 미세튜닝.

### 질문·답
| Q                       | A                                                                              |
| ----------------------- | ------------------------------------------------------------------------------ |
| 신경망 vs LLM?             | 신경망 ⊃ LLM. LLM = Transformer 디코더 + next-token 학습. 구조보다 **학습 목표**가 가름           |
| BERT?                   | 인코더만. 양방향. MLM(15% 가리고 맞힘). 이해 잘함, 생성 못함                                       |
| LLM vs NLP?             | NLP = 분야, LLM = 그 안 도구. 옛 NLP는 작업마다 모델, LLM은 하나로 프롬프트                          |
| 레이블 필요?                 | 사전학습 X(자기지도). SFT·RLHF는 사람 데이터 O                                               |
| 스팸 분류는 레이블 필요하다던데?      | 레이블 사라진 게 아님. 사전학습이 언어지식 미리 배워서 zero/few-shot 가능. 평가·고정확도엔 여전히 필요              |
| 지시 vs 분류 미세튜닝 데이터?      | 지시 = "지시→답변" 여러 작업 섞임. 분류 = "텍스트→클래스" 한 작업                                     |
| 셀프 레이블링?                | 원문 한 칸 밀어 다음 token = 정답. **정답 출처 = 원문**(모델 예측 아님 ≠ pseudo-labeling)            |
| 그건 BERT 아냐?             | 둘 다 셀프 레이블링. BERT = 중간 `[MASK]` 앞뒤 봄, GPT = 다음 token causal mask 앞만 봄          |
| 대규모 학습 방법?              | 수집→정제→토큰화→x/y 쌍→`forward→CE loss→backward→step` 반복. 초기 loss ≈ ln(vocab)        |
| 자기회귀 생성?                | 출력 다시 입력. `logits[:, -1, :]`만 씀. greedy/샘플링/temperature/top-k/top-p            |
| KV 캐시?                  | 과거 token K,V는 causal이라 안 바뀜 → 저장해서 재사용. 새 token Q만 계산                          |
| 컨텍스트 크기?                | 한 번에 보는 최대 token 수 = 과제 `context_length`(32/64/128). pos_emb·mask·생성 자르기 3곳 제한 |
| y 크기 기준?                | 아님. **x(입력) 길이 T** 기준. y는 loss용                                                |
| 기억력 관계?                 | 장기 = 가중치, 단기 = 컨텍스트. 밖은 완전 잊음. 채팅앱은 이전 대화 매번 다시 보냄                             |
| MQA/GQA/PagedAttention? | KV 캐시 줄이기. MQA = K,V 1세트 공유, GQA = 그룹별 공유, Paged = 메모리 페이지 배치                  |
| GQA vs 양자화?             | GQA = K,V 개수↓(설계), 양자화 = 숫자당 비트↓(학습 후). 같이 씀                                   |
| head?                   | attention 계산 한 세트. `d_out = H × D`                                             |

**핵심 모범답**: LLM = 대량 텍스트를 한 칸 밀어 만든 정답으로 다음 token 예측 → CE loss → 역전파. GPT = causal self-attention+MLP+residual+LayerNorm 블록 쌓음, 마지막 위치 확률로 token 뽑아 붙이고 반복.

---

## [day2] byte-level BPE (교재 2.1~2.5)

**핵심 질문**: 문자열 왜 그대로 모델 못 넣음? BPE 뭘 학습?

### 책
- 2.1 신경망 = 숫자만 → 텍스트를 벡터로(임베딩).
- 2.2 텍스트 → token 쪼개기(정규식, 공백·구두점).
- 2.3 token → ID. 어휘사전 = `sorted(set(...))` 후 번호.
- 2.4 특수 token `<|unk|>`, `<|endoftext|>` 끝에 extend.
- 2.5 BPE(tiktoken GPT-2): 처음 본 단어도 서브워드·바이트로 쪼갬 → unk 불필요. vocab 50,257.
- 과제 차이: tiktoken X, 직접 구현. 특수 `<pad>0 <unk>1 <bos>2 <eos>3`, byte 4~259, merge 260~.

### 구현 (`src/bpe.py`)
- `get_pair_counts`: `zip(ids, ids[1:])`로 이웃 pair 셈. **겹쳐도 셈** `[5,5,5]→{(5,5):2}`.
- `merge_pair`: 왼쪽부터, 겹치지 않게 `[5,5,5]→[99,5]`. 원본 수정 X.
  - 내 버그: `&`(비트연산) → `and`, new_id 두 번 넣음, range 마지막 누락, 마지막 index 조건 `len(ids) <= i+1`.
- `train` 루프: 셈 → `max(counts, key=lambda p:(counts[p], -p[0], -p[1]))` → 빈도<2면 멈춤 → new_id=`len(id_to_token)` → bytes 이어붙임 → id_to_token·token_to_id·merges 등록 → `ids = merge_pair(...)`.
  - 내 버그: corpus(문자열) 셈, merge 반환값 버림, merges 기록 누락, 동률 규칙 없음, unpack 모양 틀림.
- 결과 `"aaabdaaabac"` → merges `aa, ab, aaab`, encode `[262,104,262,101,103]`. 17 테스트 통과.

### 질문·답
| Q | A |
|---|---|
| token 중간 삽입? 재정렬 느림? | 항상 끝에 append. ID = 임베딩 행 번호라 밀리면 모델 망가짐 |
| 책은 알파벳 정렬하던데? | 정렬은 처음 한 번(재현성). 이후 ID 고정 |
| 특수 token 왜 따로/끝에? | 텍스트에 없는 제어용. 앞에 둬도 됨(BERT·LLaMA). 학습 후 추가는 반드시 끝 |
| 사전에 없는 단어? | V1 KeyError → V2 unk → BPE는 바이트까지 쪼개서 없음 |
| BPE 어휘 만드는 법? | 바이트 256 시작 → 최빈 pair 합침 반복. 결과 = vocab + merges(순서=우선순위) |
| 디코딩 깨짐? | 전체 한 번에 decode면 안 깨짐. 한글 token 따로 decode하면 `�` (스트리밍 버퍼로 해결) |
| 의미 단위 안 맞게 잘림? | 맞음. 빈도 기준이라. strawberry r 세기 약함. attention이 조합 해석 |
| 오타? | tokenizer는 그냥 다르게 자름. 알아보는 건 모델(문맥·데이터) |
| tokenizer 틀림? | 규칙 기반이라 안 틀림. 글리치 token 정도 예외 |
| 단어 경계 넘어 합침? | 안 함. pre-tokenization(정규식)으로 먼저 자름 |
| corpus? | 학습용 텍스트 모음. 과제 = NSMC 리뷰 |
| vocab_size? | token 최대 종류. 기본 260 → merge 최대 `vocab_size-260`. 크면 token 수↓ 모델↑ |
| bytes 왜 기록? | decode 때 ID → 원문 복원용 |
| 한글 잘 됨? | 됨. `뷁햏`도 byte로. token 경계 ≠ 글자 경계 → 끝까지 펼친 뒤 한 번 decode |
| 256 바이트에 뭐? | 알파벳 아님. byte 값 0~255 전부. 128~255 = UTF-8 조각 |
| merge 순서 왜 학습 순? | 문장 빈도순이면 같은 단어도 문맥 따라 다르게 쪼개짐. 규칙 고정 필요 |
| 빈도 1 pair 왜 안 합침? | 암기(과적합). 압축 이득 0, vocab 낭비, 학습 신호 부족 |

**selfcheck 모범답**
- byte token = byte 1개(4~259). merge token = 자주 붙은 pair 합친 것(260~). 글자 경계 무시.
- 한글 복원: merge token이 원래 bytes 보존 → 끝까지 펼친 뒤 한 번 UTF-8 decode.
- 반복 1번: 최빈 pair(동률 작은 ID) 고름 → vocab·merges 기록 → vocab_size 도달 or 빈도<2면 멈춤.

---

## [day3] Next-token Dataset·Embedding (교재 2.6~2.8)

**핵심 질문**: input/target 왜 한 칸 차이? 같은 token 위치 어떻게 표현?

### 책
- 2.6 슬라이딩 윈도: `x = ids[i:i+L]`, `y = ids[i+1:i+L+1]`. stride = 미는 칸. Dataset + DataLoader(batch, shuffle, drop_last).
- 2.7 token 임베딩: `nn.Embedding(vocab, C)` = 룩업 표. one-hot × Linear(bias X)와 같음, 더 빠름. 처음 랜덤 → 학습.
- 2.8 위치 임베딩: attention 순서 모름 → 위치 벡터 더함. 절대 vs 상대. GPT = 절대 + 학습형. `tok(B,T,C) + pos(T,C)` → broadcast.

### 구현 (`src/dataset.py` `GPTDatasetV1.__init__`)
- `for i in range(0, len(ids) - max_length, stride)` → input/target 잘라 tensor append.
- 내 실수: 끝값 `max_length*stride` → `len` → `len-1` → **`len - max_length`**.

### 질문·답
| Q | A |
|---|---|
| 768차원 = Q,K,V? | 아님. 768 = hidden 차원(d_model). Q,K,V는 그걸 변환한 중간값 |
| 위치마다 768차원? | 위치 = 문장 몇 번째 token. token마다 768 벡터 1개 = 공간 속 점 1개 |
| Q,K,V 뭐함? | Q 검색어, K 이름표, V 내용. Q·K 점수 → softmax → V 섞어 내 점 이동 |
| 새 token 생김? | 안 생김. 기존 점 좌표만 이동(문맥 흡수) |
| 문맥 어디 저장? | 768 숫자 자체가 문맥 |
| 샘플 왜 자름? | pos_emb·(T,T) 메모리 제한, 배치 길이 맞춤, 업데이트 횟수↑ |
| stride? | 창 미는 칸. 작으면 샘플↑ 겹침↑ 과적합 위험. `= max_length`면 겹침 0 |
| DataLoader? | Dataset 샘플 B개 묶어 `(B,T)` |
| target = 정답지? | ㅇㅇ. 한 칸 밀기 = 자기지도 |
| 임베딩 = 바꾼다? | 층(표) vs 벡터(행). 같은 말 |
| 텐서? | 다차원 배열. GPU·autograd |
| 작은 배치 메모리↓·잡음↑? | 활성값 ∝ B. gradient 추정 표본 적음 ∝ 1/√B |
| 임베딩 층 위치? | 모델 맨 앞. Day7 forward에서 씀 |
| 왜 ID 거침? | 표 행 번호 필요. 문자열 무한 → 유한 vocab |
| 입력 임베딩? | tok + pos. 블록 들어가기 직전 |
| B,T,C? | Batch, Time(token 수), Channel(emb_dim) |
| broadcast? | 작은 쪽 복사한 셈. 뒤 축부터 맞춤, 같거나 1이거나 없으면 OK |

**selfcheck 모범답**
- 핵심: 다음 token 맞히려 target 한 칸 밈. 위치는 pos 임베딩 더해 구분.
- A1: input[0..i] 보고 target[i] 예측. 창 하나 = 예측 T개.
- A2: stride 작음 → 샘플↑ 창 겹침. 데이터↑ but 중복 → 과적합.
- A3: token emb = 의미, pos emb = 위치. 더해서 같은 token도 위치마다 다름.

---

## [day4] Single-head Attention (교재 3.1~3.4, 3.5.1)

**핵심 질문**: token 하나가 다른 token 얼마나 참고? 무슨 계산?

### 책
- 3.1 RNN 인코더-디코더: 전부 은닉상태 1개로 압축 → 긴 문장 앞 잊음.
- 3.2 바흐다나우 attention → 트랜스포머 셀프 attention.
- 3.3 간소화 셀프 attention(가중치 W 없음, Q=K=V=x): 점곱 점수 → softmax 가중치 → 가중합 문맥벡터. `X@Xᵀ` 한 번에.
- 3.4 학습형: `W_q, W_k, W_v` 투영. 점수 `Q@Kᵀ / √d_k`. 스케일 = 차원 크면 softmax 쏠림 방지. `SelfAttention_v1/v2`(nn.Linear).
- 3.5.1 causal mask: `triu(diagonal=1)` 미래 칸 `-inf` → softmax 0.
- 수학: 점곱 = `|x||q|cosθ` 유사도, 행렬곱 = 점곱 묶음, softmax = 양수·합1.

### 구현 (`src/attention_practice.py` `scaled_dot_product_attention`)
```
score = q @ k.transpose(-2,-1) / √D
score = score.masked_fill(mask, -inf)
w = softmax(score, dim=-1)
ctx = dropout(w) @ v   # 반환 attn_weights는 dropout 전
```
- 내 버그: kᵀ 안 함, `keys.T`(3D 이상 전축 뒤집힘) → **`transpose(-2,-1)`**, float mask. 10 테스트 통과.

### 질문·답
| Q | A |
|---|---|
| attention? | 단어마다 다른 단어 얼마나 볼지 점수(Q·K) → softmax → V 섞음 |
| self vs cross? | Q,K,V 출처만 다름. self = 같은 문장, cross = Q 내 문장 K/V 다른 문장(번역) |
| GPT 둘 다 씀? | self만. 질문+생성 token 한 줄 시퀀스라 다 봄 |
| 외부 메모리 cross로? | 가능(RETRO). 주류는 RAG(입력에 붙임) |
| 간소화 = 가중치 없음? | 학습 파라미터 W 없음. attention 가중치 α는 있음 |
| mask 이유? | 학습 때 정답이 입력 안에 있음 → 컨닝 방지. T개 예측 병렬 |
| 0 말고 -inf? | softmax 전 0은 "0점 후보", e⁰=1 살아남음. -inf → e^-inf=0 |
| 단어가 왜 벡터? | ID = 이름표(의미 X). 특징 점수 묶음 → 비슷하면 가까움, 학습으로 채움 |
| PyTorch 문법? | 내적 `@`, mask `masked_fill`, √ `** 0.5`, 축 `shape[-1]`, softmax `dim=-1`, 가중합 `w @ v`, dropout = `nn.Dropout` 객체 호출 |

---

## [day5] Causal Multi-Head Attention (교재 3.5.2~3.5.3, 3.6)

**핵심 질문**: head들 서로 다른 관계 배우게 계산 어떻게 나눔? mask 미래 어떻게 막음?

### 책
- 3.5.2 attention 가중치에 dropout. 3.5.3 `CausalAttention` 클래스(batch, `register_buffer` mask).
- 3.6.1 `MultiHeadAttentionWrapper`: CausalAttention 진짜 여러 개 `nn.ModuleList` → `cat(dim=-1)`. 이름 = 감싸기만 함.
- 3.6.2 `MultiHeadAttention`: 큰 W 하나 → view로 head 나눔 → 배치 행렬곱 한 번. 더 효율.
- 3.7 요약: 정의(여러 causal attention = MHA) / 방법1(쌓기) / 방법2(배치 행렬곱). 다른 말.

### 구현 (`src/attention.py` `MultiHeadAttention.forward`)
```
q,k,v = self.W_query(x) ...                 # (B,T,d_out)
q = q.view(B,T,H,D).transpose(1,2)          # (B,H,T,D)
mask = self.mask.bool()[:T,:T] if causal_mask else None
ctx, w = scaled_dot_product_attention(q,k,v,mask,self.dropout)   # Day4 재사용
ctx = ctx.transpose(1,2).contiguous().view(B,T,self.d_out)
ctx = self.out_proj(ctx)
```
- 내 버그: `W_query = B`(레이어 덮어씀, 호출해야 함), 반환값 안 받음, q/k/v 되돌림(대상 = ctx), `.contiguous` 괄호, out_proj·return 누락. 12 테스트 통과. anyio warning 무시.

### 질문·답
| Q | A |
|---|---|
| `nn.어쩌구`? | `import torch.nn as nn` 모듈에서 점으로 꺼냄 |
| Wrapper vs MHA? | 같은 개념. 모듈 여러 개 vs 큰 모듈 하나 잘라 씀 |
| 레이어? | 가중치 든 계산 기계. `self.W_query` 만듦, `self.W_query(x)` 돌림 |
| Linear? | `y = x @ W.T + b`. 길이 바꾸고 feature 섞음 |
| feature? | 벡터 숫자 하나하나. 학습으로 생김 |
| view? | 모양만 바꿈. 개수 같고 contiguous 필요 |
| transpose? | 두 축 자리 바꿈. 메모리 그대로, stride만 바뀜 |
| contiguous? | transpose 후 메모리 순서 깨짐 → 재정렬해야 view 됨 |
| self.mask 어디? | `register_buffer` → GPU 같이 감, state_dict 저장, 학습 X |
| bool 이유? | `masked_fill`이 bool만 받음 |
| context_vec? | attention 결과. 앞 token 정보 섞은 새 벡터 |
| out_proj? | 이어붙인 head들 섞어 합침 |
| `@` 마지막 두 축만? | ㅇㅇ. 앞 축 = batch |
| T↔H 왜 바꿈? | 안 바꾸면 head끼리 score. 바꿔야 token×token, H는 batch 취급 |
| MHA 위치? | TransformerBlock 안 LayerNorm 다음. Day4 = MHA 안 attention 계산 |
| LayerNorm? | token 벡터 평균0 분산1 → scale·shift. Day6 직접 구현 |
| d_out? | Q,K,V 벡터 길이. 보통 = emb_dim (shortcut 더하려고) |
| 왜 multi-head? | softmax 1개면 분포 뭉개짐. head마다 다른 관점 동시에 |

**selfcheck 모범답**
- 핵심: d_out → H조각 `(B,H,T,D)` → head별 softmax → 관계 따로 → 합치고 out_proj. 미래 칸 softmax 전 `-inf` → weight 0 → 과거+자기만.
- Q1: matmul·softmax 마지막 두 축만 계산, 앞(B,H) batch → head 동시.
- Q2: 관점 여러 개. softmax H개 → 다른 token 동시에 봄.
- Q3: 미래 바꿔도 과거 출력 불변 = mask 작동 → 학습/생성 조건 같음.
- Q4: transpose = 읽는 순서만 바뀜 → view 전 contiguous 재정렬.

---

## [day6] LayerNorm, FeedForward, TransformerBlock (교재 4.1~4.5)

핵심 질문: attention 외에 왜 정규화, 비선형 변환, shortcut 연결이 필요한가?
-> 정규화는 층을 깊게 쌓아도 값이 일정하게 맞춰서 기울기 손실 및 폭주 문제 예방함
비선형 변환은 값을 실제로 가공하는 곳
shortcut은 역전파 때 기울기를 그대로 출력층까지 전달해줌 즉 기울기 손실 예방


책 133쪽 '파이토치의 신경망 모듈을 사용해 간소화된 GPT 모델을 정의합니다.' -> 어떻게? Gpt모델이 파이토치에 있는 건가? -> nn.Module을 상속 받아서 만든다(부품)

로짓(logit)이란? 소프트맥스 함수나 시그모이드 함수를 사용해 확률로 변환하기 전의 출력 값을 의미함.

책 134쪽 '입력의 첫 번째 토큰은 출력에 들어있지 않습니다.' -> 왜? -> 모든 위치에서 다음 토큰을 예측해서 정답이 한 칸씩 밀림(각 토큰의 자리에서 다음 예측 토큰을 출력 토큰에 넣음)

책 136쪽 '그레이디언트 소실' -> 앞쪽 층일수록 0에 가까워짐. 앞쪽 층의 가중치가 거의 업데이트되지 않음
책 136쪽 '그레이디언트 폭주' -> 앞쪽 층일수록 엄청나게 커짐. 손실이 들쭉날쭉 하거나 NaN이나 inf가 나옴

책 136쪽 '단위 분산' -> 평균 0, 분산이 1인 분산. 그레이디언트 소실 및 폭주를 방지함.

책 138쪽 '평균, 분산 연산에 keepdim=True 사용하면 출력 텐서의 차원이 입력 텐서와 동일하게 유지됨' -> 그래서 무슨 의미가 있는데? -> LayerNorm의 broadcast할 때 에러나 버그가 없음 (dim=-1과는 전혀 다름)

140p 'LayerNorm에서 사용하는 eps' eps의 값은 보통 몇일까? -> 1e-5 정도가 기본값. 이유는 너무 크면 var보다 의존하게 되고, 너무 작으면 fp16에서 표현하지 못해 0이 됨(보호X).

141p '층 정규화 vs 배치 정규화' -> 
||배치 정규화|층 정규화|
|---|---|---|
|**배치 크기 의존**|있어요. 배치가 작으면 통계가 불안정해요|없어요. 샘플 하나로 계산하니까요|
|**학습 vs 추론**|다르게 동작해요. 추론 때는 학습 중에 모아 둔 이동 평균을 써요|똑같이 동작해요|
|**다른 샘플의 영향**|받아요. 같은 배치의 다른 샘플이 내 결과를 바꿔요|받지 않아요|
|**길이가 다른 시퀀스, 패딩**|다루기 어려워요|문제없어요|
|**주로 쓰는 곳**|CNN (이미지)|Transformer, RNN (텍스트)|
최신 LLM은 층 정규화를 더 단순하게 만든 **RMSNorm**을 써요.
RMSNorm은 뭐야? -> 평균 빼기 생략, 크기만 맞춤. ("평균이 이미 0 근처라고 보고 크기만 맞추는" 방식이라고 이해해도 됨) 더 싸고, 성능 비슷 (파라미터 절반 scale, shift -> scale만)
책에선 왜 안 쓰나? -> GPT2 구현이 목표. + openAI가 공개한 가중치를 적용할 예정(scale과 shift가 RMSNorm엔 적용 안 됨.)

142p "GELU와 SwiGLU는 각각 가우스 오차 함수와 시그모이드 GLU" 기존 ReLU와의 차이점? -> 차이는 음수 입력 처리와 부드러움. 
||ReLU|GELU|SwiGLU|
|---|---|---|---|
| 0 근처 | 꺾임 | 부드러움 | 부드러움 |
| 음수 입력 | 0 (죽을 수 있음) | 작은 음수 (살아 있음) | 작은 음수 (살아 있음) |
| 종류 | 활성화 함수 | 활성화 함수 | 게이트 구조 (FFN 설계) |
| 사용 모델 | 옛 CNN 등 | **GPT-2, BERT (책)** | LLaMA, Mistral, PaLM |

145p 'FeedForward' -> 트랜스포머 블록 안에 있는 작은 신경망. 토큰 하나하나 따로 처리 -> Attention vs FeedForward -> 각각 토큰끼리 정보 주고받기, 토큰 하나 안에서 정보 가공 -> 왜 차원을 4배로 넓힐까? -> 좁은 차원에서 여기저기 걸쳐있던 특징들을 풀어주고 풍부한 표현 공간 탐색 가능함 -> 왜 이걸 활성화 함수를 사이에 두고? -> 기존 768차원 갖곤 활성화 함수가 검사할 수 있는 패턴이 적음 늘리면? 한 토큰에 대해 검사할 게 많아짐 -> 모델 용량 증가(표현력, 학습 최대치 증가)

147p '숏컷 연결' 층의 입력을 그대로 출력에 더해줌. 원래 값에서 학습된 부분에만 차이가 남 (층은 원래 값에 더할 차이(수정분)만 학습하고, 출력은 원래 값 + 그 차이)

147p '숏컷 연결은 그레이디언트 소실 문제를 완화하기 위해 제안됨' 어떻게 완화할 수 있을까? 입력값을 출력에 더해준다고 완화가? -> x를 더해줌(x는 미분해도 1이니 최소치 1이 생김)

153p 'Pre-LN과 Post-LN' 차이점 -> post는 원조 트랜스포머 구조고 잘 되면 성능이 약간 좋지만 학습시키기 어려움. pre는 gpt2, 최신 LLM에 사용되고 성능 아주 약간 줄지만 안정적임

### Self-Check
1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
	내 답: 토큰의 feature값들을 묶어서 계산. 이유는 모르겠습니다
	모범 답: 토큰 하나의 feature값들을 묶어서 계산. 그래야 batch크기가 다른 토큰과 상관없이 벡터마다 스케일이 맞춰지고, 층의 깊이도 깊어짐.
2. **attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?**
	내 답: attention.
	모범 답: attention.
3. **shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?**
	내 답: 모르겠습니다
	모범 답: ffn후에 계산하는 x + f(x)는 원소별 계산이라 shape이 같아야 함. 그래서 되돌림


---

## [day7] GPTModel, language modeling loss, greedy generation (교재 4.6~4.7, 5.1(5.1.1~5.1.3), 5.2, 5.4)

핵심 질문: token ID는 어떻게 vocabulary logits가 되며 next-token loss는 어떻게 계산하는가?
내 답: 토큰 임베딩으로 토큰을 벡터로 만들고, 위치 임베딩으로 토큰 순서를 넣고, 트랜스포머 블록을 통과하고, 정규화 한 후 점수로 변경하여 logits가 됩니다.
정답을 입력보다 1칸 밀어 다음 토큰 정답을 알고, 크로스 엔트로피로 정답 토큰의 확률의 -log를 구해 평균 냄

![[스크린샷 2026-12-08 102253.png]]

p.159 '가중치 묶기, 원본 GPT-2 구조는 토큰 임베딩 층의 가중치를 출력 층에 재사용합니다.' 가중치 묶기가 뭐지? 장단점? 왜? 어떻게? -> 입력 쪽 토큰 임베딩 행렬(tok_emb, 토큰 ID를 벡터로 바꿈, (50257, 768))을 출력층(out_head, 벡터를 각 토큰의 점수(logits)로 바꿈, (50257, 768))에서 재사용.
pros: 파라미터 3860만개 빠짐. 입력과 출력의 표현 공간이 하나로 맞춰짐(입력에서 비슷한 벡터가 출력 점수도 비슷해짐)
cons: 표현력 제한(입력에 좋은 표현과 출력에 좋은 표현이 다를 수도 있지만 공통 행렬이 관리함), 성능 하락, 학습 중 기울기 충돌 가능(
구체적인 예: "New York"
- `"New"` 다음에는 `"York"`가 자주 옵니다.
- 출력 쪽은 `"New"`를 읽은 뒤의 hidden 벡터 h가 **York의 행과 가까워지기**를 원합니다.
- 그런데 Pre-LN 구조에서는 residual 경로 때문에 h에 입력 임베딩 `emb("New")`가 그대로 많이 섞여 있습니다.
- 그래서 h는 **New의 행 자체와도 가깝고**, 결과적으로 `"New"`의 logit도 높아집니다. 방금 읽은 토큰을 다시 예측하려는 경향이 생기는 것입니다.
- 이걸 막으려면 출력 쪽 gradient는 "New 행을 h에서 멀어지게" 밀어야 합니다. 반면 입력 쪽 gradient는 New 행이 New다운 정보를 담기를 원합니다. **같은 행을 서로 다른 방향으로 미는 것**, 이게 충돌입니다.
), 
모델 커질수록 이점 하락

p.163 '이를 통해 모델이 가장 가능성 있는 토큰을 샘플링하는 그리디 디코딩(greedy
decoding)에 대해 설명할 수 있습니다.' 그리디 디코딩이 뭘까? -> 매 토큰 생성마다 가장 확률이 높은 토큰 하나를 이어 붙이는 생성 방식

p.164 '.eval() 모드' eval()이 어떤 역할이였지? -> 모델을 평가(추론) 모드로 변경하는 함수 -> 학습 모드도 있나? -> .train() -> 차이점은? -> dropout 사용, 현재 배치 통계 사용 등이 있음

p.186 '학습률 웜업(learning warmup), 코사인 감쇠(cosine annealing), 그레이디언트 클리핑(gradient 이ipping)과 같은 고급 기법에 관심이 있다면 부록 D를 참고하세요' 각각 뭐지? -> 
학습률 웜업: 초반에 학습률 낮게 시작 후 목표까지 점점 올림. 왜: 처음엔 가중치 랜덤이라 한 번에 많이 학습하면 loss 튐. + Adam계열 옵티마이저 초반 통계 부정확.
코사인 감쇠: 학습률 웜업 후 다시 점점 작아지는 형태로 학습률 내림. 왜: 학습률 크면 최고점 주변에서 진동만 함.
그레이던트 클리핑: 기울기 너무 크면 방향은 그대로, 길이만 줄여서 적용. 왜: 기울기 폭발 시 값 깨짐 방지.

p.189 'AdamW' -> 기존 Adam의 가중치 decay가 기울기에 따라 달라지던 문제를 해결함.

###### self check
1. final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
	내 답: 
	모범 답: 
2. position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
	내 답: 
	모범 답: 
3. 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
	내 답: 
	모범 답: 
4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?
	내 답: 
	모범 답: 

---
## [day8] **감성 분류 head와 작은 통합 실행** (교재: 6.1~6.3, 6.5~6.7)
핵심 질문: 다음 token을 예측하는 backbone을 문장 분류에 어떻게 재사용하는가? 
backbone(임베딩~final_norm)은 그대로 두고, out_head만 `Linear(768→50257)`에서 `Linear(768→2)`로 교체한다. 출력 `[B, T, 2]` 중 마지막 non-pad 토큰의 로짓만 골라 레이블과 CE loss로 학습하고, 업데이트는 out_head + 마지막 블록 + final_norm만 한다.

p.213
지시 미세 튜닝: 구체적인 지시 데이터를 통해 LLM 훈련. 자연어 프롬프트로 설명된 작업을 이해하고 실행하는 능력을 키움
분류 미세 튜닝: 모델이 '스팸'과 '스팸 아님'같은 일련의 클래스 레이블을 인식하도록 훈련. 대신 훈련 과정에서 만난 클래스만 예측함.

장단: 지시 미세 튜닝은 다재다능하지만 데이터셋과 컴퓨팅 자원이 많이 필요하고, 분류 미세 튜닝은 데이터와 컴퓨팅 자원이 덜 필요하지만, 훈련된 특정 클래스에서만 사용이 제한됨.

p.219
데이터셋 로더 방식 2가지
1. 데이터셋이나 배치에 있는 가장 짧은 길이의 메시지에 맞춰 모든 메시지를 잘라냅니다
2. 데이터셋이나 배치에 있는 가장 긴 길이의 메시지에 맞춰 모든 메시지에 패딩을 추가합니다.
장단: 첫 번째는 계산 비용 저렴, 대신 데이터 손실 생겨 모델 성능 하락. 두 번째는 반대

p.229
분류 모델 만드려면 최종 선형층에서 768개 은닉 유닛을 단 2개 유닛에 매핑하는 작업이 필요함![[스크린샷 2026-12-09 102747.png|413]]

p.231
LLM을 미세 튜닝 할 때, 앞쪽 신경망 층은 보통 기본적인 언어 구조와 의미를 감지하기 때문에, 출력에 가까운 층만 미세튜닝해도 충분한 경우가 많음.

p.235
출력층을 2개 유닛으로 바꾸면 레이블로 변환해야 하는데, 왜 마지막 출력 토큰만 쓰나?  
→ 코잘 어텐션 마스크 때문에 마지막 토큰만 전체 문맥을 봄 
→ 그럼 이전 토큰은 토큰? 레이블?
→ 둘 다 아님. 마지막 토큰에 정보를 넘겨주는 문맥 벡터

정리
- 6.1 미세튜닝 2종류. **지시** = 프롬프트로 여러 작업 수행, 다재다능하지만 데이터·자원 많이 듦. **분류** = 정해진 클래스만 출력, 데이터·자원 적게 듦.
- 6.2 SMS 스팸 데이터(ham 4825 / spam 747) → ham을 747개로 줄여 언더샘플링 → `ham→0, spam→1` → train 70 / val 10 / test 20.
- 6.3 길이가 제각각이라 가장 긴 문장에 맞춰 **패딩**(pad = 50256). val·test는 train 최대 길이(120)로 자름. 배치 = `[8, 120]`, 레이블 = `[8]`.
- 6.5 출력층 `Linear(768→50257)` → `Linear(768→2)`로 교체. 전부 동결한 뒤 **out_head + 마지막 블록 + final_norm만 학습**. 출력 `[B, T, 2]` 중 **마지막 토큰**만 씀(코잘 마스크 때문에 마지막 토큰만 전체 문맥을 봄).
- 6.6 `logits[:, -1, :]` → `argmax` = 레이블. softmax는 생략 가능. 정확도는 미분이 안 돼서 **CE loss를 대리 손실**로 씀. 학습 전 정확도 ≈ 50%(랜덤 수준).
- 6.7 학습 루프는 사전학습과 거의 같음. 차이 = 토큰 수 대신 샘플 수를 세고, 텍스트 생성 대신 정확도 계산. AdamW `lr=5e-5`, 5 epoch → test 95.67%. `classify_review` = 인코딩 → 패딩 → 마지막 로짓 argmax.
- 과제와 다른 점: 스팸 대신 **NSMC 감성**, GPT-2 가중치 대신 **직접 사전학습한 backbone**, `[:, -1, :]` 대신 **마지막 non-pad 위치** 사용(짧은 리뷰가 pad 위치 출력을 쓰지 않도록).