# -*- coding: utf-8 -*-
"""
padding 방향 × 읽는 위치 비교 실험.

    A: 오른쪽 padding + 마지막 non-pad   (과제 방식, finetune.last_token_logits)
    B: 오른쪽 padding + [:, -1]          (교재 방식)
    C: 왼쪽  padding + [:, -1]           (선택 실행: --modes C, 발표에서는 제외)
    D: 오른쪽 padding + 첫 토큰 [:, 0]    (대조군: 자기 자신만 보는 칸)

방식마다 같은 Light backbone에서 출발해 분류기를 **따로** 학습하고,
1) val 정확도  2) 리뷰 길이별 정확도  3) PAD 개수를 바꿔 평가했을 때 예측 변화율
4) 실제로 흔한 입력 방식 두 가지로 넣었을 때의 정확도와 답이 바뀐 비율
   - 한 문장씩 PAD 없이 (리뷰 하나를 바로 분류할 때)
   - 8개 / 32개씩 묶어 배치마다 가장 긴 리뷰에 맞춰 PAD (흔한 배치 처리)
을 측정합니다. 학습은 모두 64칸 고정 그대로입니다.

실행 (프로젝트 루트에서):
    python CDH/experiments/padding_experiment.py
    python CDH/experiments/padding_experiment.py --seeds 42 --epochs 1      # 빠른 확인
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer                                    # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA, assert_vocab_match  # noqa: E402
from finetune import (last_token_logits, load_sentiment_jsonl,  # noqa: E402
                      prepare_for_classification)
from model import GPTModel                                      # noqa: E402
from train import load_checkpoint                               # noqa: E402
from utils import get_device, set_seed                          # noqa: E402

MODES = {
    "A": {"side": "right", "readout": "nonpad", "desc": "오른쪽 + 마지막 non-pad"},
    "B": {"side": "right", "readout": "last",   "desc": "오른쪽 + [:, -1]"},
    "C": {"side": "left",  "readout": "last",   "desc": "왼쪽 + [:, -1]"},
    "D": {"side": "right", "readout": "first",  "desc": "오른쪽 + 첫 토큰 (대조군)"},
}


# ---------------------------------------------------------------- 데이터
def pad_ids(ids, length, pad_id, side):
    """ids를 length 길이로 맞춥니다. side='right'면 뒤에, 'left'면 앞에 PAD."""
    pads = [pad_id] * (length - len(ids))
    return ids + pads if side == "right" else pads + ids


class PaddedDataset(Dataset):
    """NSMCDataset과 같지만 padding 방향을 고를 수 있습니다."""

    def __init__(self, encoded, labels, max_length, pad_id, side):
        self.x = [pad_ids(t, max_length, pad_id, side) for t in encoded]
        self.y = labels

    def __getitem__(self, i):
        return torch.tensor(self.x[i], dtype=torch.long), torch.tensor(self.y[i], dtype=torch.long)

    def __len__(self):
        return len(self.y)


def encode_rows(rows, tok, max_length):
    """빈 리뷰는 버리고, max_length보다 길면 앞부분만 남깁니다."""
    enc, labels, raw_len = [], [], []
    for r in rows:
        ids = tok.encode(r["text"])
        if not ids:
            continue
        raw_len.append(len(ids))
        enc.append(ids[:max_length])
        labels.append(int(r["label"]))
    return enc, labels, raw_len


# ---------------------------------------------------------------- 읽는 위치
def readout_logits(model, x, mode, pad_id):
    if MODES[mode]["readout"] == "nonpad":
        return last_token_logits(model, x, pad_id)   # 과제에서 구현한 함수 그대로
    if MODES[mode]["readout"] == "first":
        return model(x)[:, 0, :]                      # 대조군: 첫 토큰은 자기 자신만 봄
    return model(x)[:, -1, :]                         # 교재 방식


# ---------------------------------------------------------------- 학습 / 평가
def build_classifier(ckpt, device):
    model = GPTModel(LIGHT_CONFIG)
    if ckpt:
        load_checkpoint(model, None, ckpt, device)
    model = prepare_for_classification(model, num_classes=2)
    return model.to(device)


def train(model, loader, mode, pad_id, device, epochs, lr):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.1)
    for ep in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(readout_logits(model, x, mode, pad_id), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        print(f"    epoch {ep + 1}/{epochs}  train loss {total / n:.4f}")


@torch.no_grad()
def predict(model, batch_ids, mode, pad_id, device):
    """길이가 같은 입력 리스트를 한 번에 예측합니다. (예측, 확률) 반환."""
    x = torch.tensor(batch_ids, dtype=torch.long, device=device)
    probs = torch.softmax(readout_logits(model, x, mode, pad_id), dim=-1)
    return probs.argmax(-1).tolist(), probs[:, 1].tolist()


def bucket_of(raw_len, max_length):
    if raw_len >= max_length:
        return "long (잘림)"
    if raw_len <= 10:
        return "short (<=10)"
    return "mid (11~63)"


@torch.no_grad()
def evaluate(model, enc, labels, raw_len, mode, pad_id, device, max_length, bs=128):
    model.eval()
    side = MODES[mode]["side"]

    # 1) 학습과 같은 형식(64 고정)으로 정확도 + 길이별 정확도
    preds = []
    for i in range(0, len(enc), bs):
        batch = [pad_ids(t, max_length, pad_id, side) for t in enc[i:i + bs]]
        preds += predict(model, batch, mode, pad_id, device)[0]
    correct = [int(p == y) for p, y in zip(preds, labels)]
    buckets = {}
    for c, L in zip(correct, raw_len):
        b = buckets.setdefault(bucket_of(L, max_length), [0, 0])
        b[0] += c
        b[1] += 1

    # 2) PAD 개수를 바꿔 평가: 실제 길이 n인 리뷰를 n(PAD 0개), 중간, 64(학습 형식)로 맞춰 비교
    changed, max_prob_diff, n_tested = 0, 0.0, 0
    for t, p64 in zip(enc, preds):
        n = len(t)
        if n >= max_length:
            continue                               # PAD가 없는 리뷰는 제외
        lengths = sorted({n, (n + max_length) // 2, max_length})
        outs = [predict(model, [pad_ids(t, L, pad_id, side)], mode, pad_id, device)
                for L in lengths]
        labels_v = [o[0][0] for o in outs]
        probs_v = [o[1][0] for o in outs]
        changed += int(any(lv != p64 for lv in labels_v))
        max_prob_diff = max(max_prob_diff, max(probs_v) - min(probs_v))
        n_tested += 1

    # 3) 실제로 흔한 입력 방식 두 가지 (학습은 64칸 고정 그대로, 평가 입력만 바꿈)
    #    nopad  : 한 문장씩 PAD 없이 넣기
    #    dynamic: 8개 / 32개씩 묶어 배치마다 가장 긴 리뷰에 맞춰 PAD
    nopad = [None] * len(enc)
    by_len = {}
    for i, t in enumerate(enc):
        by_len.setdefault(len(t), []).append(i)
    for idxs in by_len.values():                  # 길이가 같은 것끼리 묶으면 PAD 없이 한 번에 계산 가능
        for k in range(0, len(idxs), bs):
            chunk = idxs[k:k + bs]
            out = predict(model, [enc[i] for i in chunk], mode, pad_id, device)[0]
            for i, p in zip(chunk, out):
                nopad[i] = p
    dynamic = {}
    for group in (8, 32):
        dyn_acc, dyn_chg = [], []
        for shuffle_seed in range(3):             # 어떤 리뷰끼리 묶이느냐의 우연을 줄이려고 3번 반복
            perm = list(range(len(enc)))
            random.Random(shuffle_seed).shuffle(perm)
            dyn = [None] * len(enc)
            for k in range(0, len(perm), group):
                chunk = perm[k:k + group]
                L = max(len(enc[i]) for i in chunk)
                out = predict(model, [pad_ids(enc[i], L, pad_id, side) for i in chunk], mode, pad_id, device)[0]
                for i, p in zip(chunk, out):
                    dyn[i] = p
            dyn_acc.append(sum(int(p == y) for p, y in zip(dyn, labels)) / len(enc))
            dyn_chg.append(sum(int(a != b) for a, b in zip(dyn, preds)) / len(enc))
        dynamic[str(group)] = {"acc": sum(dyn_acc) / 3, "chg": sum(dyn_chg) / 3}

    return {
        "val_acc": sum(correct) / len(correct),
        "bucket_acc": {k: v[0] / v[1] for k, v in buckets.items()},
        "bucket_n": {k: v[1] for k, v in buckets.items()},
        "pad_change_rate": changed / max(n_tested, 1),
        "pad_max_prob_diff": max_prob_diff,
        "pad_tested": n_tested,
        "acc_nopad": sum(int(p == y) for p, y in zip(nopad, labels)) / len(enc),
        "chg_nopad": sum(int(a != b) for a, b in zip(nopad, preds)) / len(enc),
        "dynamic": dynamic,
    }


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/light_ckpt.pth",
                    help="Light 사전학습 checkpoint. 빈 문자열이면 랜덤 초기화(동작 확인용)")
    ap.add_argument("--train", default="data/nsmc_sentiment_train.jsonl")
    ap.add_argument("--val", default="data/nsmc_sentiment_val.jsonl")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--modes", nargs="+", default=["A", "B", "D"], choices=list(MODES))
    ap.add_argument("--out", default="CDH/experiments/results.json")
    args = ap.parse_args()

    device = get_device()
    max_length = LIGHT_CONFIG["context_length"]
    tok = BPETokenizer(LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)
    pad_id = tok.get_pad_id()

    ckpt = str(ROOT / args.ckpt) if args.ckpt else ""
    if ckpt and not Path(ckpt).exists():
        sys.exit(f"checkpoint가 없습니다: {ckpt}\n노트북 Day 8에서 Light 사전학습을 먼저 실행하세요.")
    if not ckpt:
        print("[주의] --ckpt 없음: 랜덤 초기화 backbone으로 실행합니다 (동작 확인용).")

    tr_enc, tr_y, _ = encode_rows(load_sentiment_jsonl(ROOT / args.train, args.n_train), tok, max_length)
    va_enc, va_y, va_len = encode_rows(load_sentiment_jsonl(ROOT / args.val, args.n_val), tok, max_length)
    padded = sum(L < max_length for L in va_len)
    print(f"device {device} | train {len(tr_enc)} / val {len(va_enc)}")
    print(f"val 중 PAD가 붙는 리뷰: {padded}/{len(va_len)} ({padded / len(va_len):.1%}), "
          f"평균 PAD 수 {sum(max(0, max_length - L) for L in va_len) / len(va_len):.1f}개")

    results = {"config": vars(args), "runs": []}
    for mode in args.modes:
        side = MODES[mode]["side"]
        for seed in args.seeds:
            print(f"\n[{mode}] {MODES[mode]['desc']}  seed {seed}")
            set_seed(seed)
            model = build_classifier(ckpt, device)
            loader = DataLoader(PaddedDataset(tr_enc, tr_y, max_length, pad_id, side),
                                batch_size=args.batch_size, shuffle=True, drop_last=True)
            t0 = time.time()
            train(model, loader, mode, pad_id, device, args.epochs, args.lr)
            r = evaluate(model, va_enc, va_y, va_len, mode, pad_id, device, max_length)
            r.update(mode=mode, seed=seed, sec=round(time.time() - t0, 1))
            print(f"    val acc {r['val_acc']:.3f} | PAD 변경 시 예측 변화율 {r['pad_change_rate']:.1%} "
                  f"(확률 최대 차이 {r['pad_max_prob_diff']:.2e}) | {r['bucket_acc']}")
            print(f"    PAD 없이 한 문장씩: 정확도 {r['acc_nopad']:.1%}, 답 바뀜 {r['chg_nopad']:.1%} | "
                  + " | ".join(f"{g}개씩 묶음: 정확도 {v['acc']:.1%}, 답 바뀜 {v['chg']:.1%}" for g, v in r["dynamic"].items()))
            results["runs"].append(r)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # README 7장에 붙여 넣을 표 (seed 평균)
    print("\n| | 64칸 고정 정확도 | PAD 수 변경 시 예측 변화율 | PAD 없이 정확도 (답 바뀜) | 8개 묶음 (답 바뀜) | 32개 묶음 (답 바뀜) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for mode in args.modes:
        rs = [r for r in results["runs"] if r["mode"] == mode]
        avg = lambda f: sum(f(r) for r in rs) / len(rs)  # noqa: E731
        print(f"| **{mode}** {MODES[mode]['desc']} | {avg(lambda r: r['val_acc']):.1%} "
              f"| {avg(lambda r: r['pad_change_rate']):.1%} "
              f"| {avg(lambda r: r['acc_nopad']):.1%} ({avg(lambda r: r['chg_nopad']):.1%}) "
              + "".join(f"| {avg(lambda r: r['dynamic'][g]['acc']):.1%} ({avg(lambda r: r['dynamic'][g]['chg']):.1%}) " for g in ("8", "32")) + "|")
    print(f"\n결과 저장: {out}")


if __name__ == "__main__":
    main()
