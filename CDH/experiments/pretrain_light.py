# -*- coding: utf-8 -*-
"""
노트북 Day 8의 Light 사전학습 셀을 스크립트로 옮긴 것. data/light_ckpt.pth를 만듭니다.
실행 (프로젝트 루트):  python CDH/experiments/pretrain_light.py
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer                                                 # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, assert_vocab_match  # noqa: E402
from dataset import create_dataloader_v1                                     # noqa: E402
from model import GPTModel                                                   # noqa: E402
from train import train_model_simple                                         # noqa: E402
from utils import count_parameters, get_device, set_seed                     # noqa: E402


def main():
    device = get_device()
    corpus = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_corpus = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")

    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)

    ctx = LIGHT_CONFIG["context_length"]
    t0 = time.time()
    tr = create_dataloader_v1(corpus[:LIGHT_DATA["chars"]], tok, batch_size=LIGHT_TRAIN["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:LIGHT_DATA["chars"] // 10], tok,
                              batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx,
                              drop_last=False, shuffle=False)
    print(f"encode {time.time() - t0:.1f}s | train {len(tr.dataset):,} / val {len(va.dataset):,} samples")

    set_seed(42)
    model = GPTModel(LIGHT_CONFIG).to(device)
    print(f"params {count_parameters(model):,} | {len(tr)} steps/epoch | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                            weight_decay=LIGHT_TRAIN["weight_decay"])

    t0 = time.time()
    tl, vl, _ = train_model_simple(model, tr, va, opt, device,
                                   num_epochs=LIGHT_TRAIN["num_epochs"],
                                   eval_freq=LIGHT_TRAIN["eval_freq"], eval_iter=LIGHT_TRAIN["eval_iter"],
                                   start_context="이 영화는", tokenizer=tok,
                                   grad_clip=LIGHT_TRAIN["grad_clip"],
                                   ckpt_path=str(ROOT / "data/light_ckpt.pth"))
    print(f"done {time.time() - t0:.0f}s | train/val loss {tl[0]:.3f}/{vl[0]:.3f} -> {tl[-1]:.3f}/{vl[-1]:.3f}")


if __name__ == "__main__":
    main()
