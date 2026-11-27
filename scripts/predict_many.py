# -*- coding: utf-8 -*-
"""批量预测 + 准确率统计（组员 4）。

比"测一张"有说服力的地方：一次跑几十上百张，直接给准确率，还能和
`outputs/main_seed42_v1/results.csv` 里的 97.19% / 99.00% 对上。

两种输入模式
------------
1) 外部图片文件夹（需要真实标签）

    # 文件名里带数字，如 7_01.png / digit7_a.jpg / label3.png
    python scripts/predict_many.py --dir 我的图片 --pattern "digit(\\d)"

    # 文件名里没有数字，用标签表（每行 "文件名,标签"）
    python scripts/predict_many.py --dir 我的图片 --labels labels.csv

    # 同一批图，FC 与 CNN 并排对比
    python scripts/predict_many.py --dir 我的图片 --model both

2) 直接从 MNIST 测试集随机抽 N 张（标签自带，最适合现场演示）

    python scripts/predict_many.py --mnist 200 --seed 0 --model both

输出
----
    - 每个模型的 张数 / 正确数 / 准确率
    - 按类别的准确率
    - 判错的样本清单（含真实、预测、概率）
    - 可选 --out results.csv 落盘
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_transform, get_dataset_by_split   # noqa: E402
from src.models import load_model_from_checkpoint            # noqa: E402

CKPT_DIR = ROOT / "outputs" / "main_seed42_v1" / "checkpoints"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

# 从文件名里抓"孤立的单个数字"：digit7_a.png → 7；IMG_20231127_1.png → 1
DEFAULT_PATTERN = r"(?<!\d)(\d)(?!\d)"


# ---------------------------------------------------------------- 图片 → 张量
def to_mnist_tensor(pil: Image.Image) -> torch.Tensor:
    """与 predict_photo.py 同一套口径：判断极性→找墨迹→裁白边→缩到20×20→居中进28×28。"""
    from scripts.predict_photo import to_mnist_style      # 复用，避免两套实现
    processed, _ = to_mnist_style(pil)
    return build_transform()(processed)                    # [1,28,28]


def label_from_name(name: str, pattern: str) -> int | None:
    m = re.search(pattern, name)
    if not m:
        return None
    try:
        v = int(m.group(1))
    except (IndexError, ValueError):
        return None
    return v if 0 <= v <= 9 else None


# ---------------------------------------------------------------- 数据来源
def collect_from_dir(d: Path, pattern: str, labels_file: Path | None
                     ) -> tuple[list[tuple[str, torch.Tensor]], list[str]]:
    files = sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"[错误] {d} 下没有图片（支持 {', '.join(sorted(IMG_EXT))}）")

    manual: dict[str, int] = {}
    if labels_file:
        for line in labels_file.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            parts = re.split(r"[,\t]", line.strip())
            if len(parts) >= 2 and parts[1].strip().isdigit():
                manual[parts[0].strip()] = int(parts[1])

    items, skipped = [], []
    for p in files:
        label = manual.get(p.name) if manual else None
        if label is None:
            label = label_from_name(p.name, pattern)
        if label is None:
            skipped.append(p.name)
            continue
        items.append((p.name, to_mnist_tensor(Image.open(p)), label))
    return items, skipped


def collect_from_mnist(n: int, seed: int, split: str
                       ) -> tuple[list[tuple[str, torch.Tensor]], list[str]]:
    ds = get_dataset_by_split(split)                     # 已标准化，与训练同口径
    total = len(ds)
    n = min(n, total)
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(total), n))
    items = []
    for i in idxs:
        x, y = ds[i]                                     # [1,28,28], int
        items.append((f"{split}[{i}]", x, int(y)))
    return items, []


# ---------------------------------------------------------------- 推理
@torch.no_grad()
def run_model(model, items, batch_size: int = 128) -> tuple[list[int], list[float]]:
    """返回每张图的预测类别与"预测类别的概率"。"""
    model.eval()
    preds, confs = [], []
    for s in range(0, len(items), batch_size):
        chunk = items[s:s + batch_size]
        x = torch.stack([t for _, t, _ in chunk])        # [B,1,28,28]
        probs = torch.softmax(model(x), dim=1)
        conf, pred = probs.max(dim=1)
        preds.extend(pred.tolist())
        confs.extend(conf.tolist())
    return preds, confs


def report(name: str, items, preds, confs, per_class: bool, show_wrong: int) -> dict:
    truth = [y for _, _, y in items]
    n = len(truth)
    correct = sum(1 for t, p in zip(truth, preds) if t == p)
    acc = correct / n if n else 0.0
    print(f"{name.upper():<5}{n:>6}{correct:>7}{acc * 100:>9.2f}%")

    if per_class:
        print("      每类准确率：", end="")
        parts = []
        for c in range(10):
            tot = sum(1 for t in truth if t == c)
            if tot == 0:
                continue
            hit = sum(1 for t, p in zip(truth, preds) if t == c and p == c)
            parts.append(f"{c}:{hit / tot * 100:.1f}%")
        print("  ".join(parts))

    wrong = [(nm, t, p, c) for (nm, _, t), p, c in zip(items, preds, confs) if t != p]
    if wrong and show_wrong:
        print(f"      判错 {len(wrong)} 张，前 {min(show_wrong, len(wrong))} 张：")
        for nm, t, p, c in wrong[:show_wrong]:
            print(f"        {nm:<24} 真实 {t}  预测 {p}（{c * 100:.1f}%）")
    return {"model": name, "n": n, "correct": correct, "acc": acc, "wrong": wrong}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="批量预测并统计准确率",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python scripts/predict_many.py --mnist 200 --model both\n"
               "  python scripts/predict_many.py --dir 我的图片 --pattern \"digit(\\d)\" --model both")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", help="图片文件夹（递归搜索）")
    src.add_argument("--mnist", type=int, help="从 MNIST 测试集随机抽 N 张")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--seed", type=int, default=0, help="--mnist 抽样种子，默认 0")
    ap.add_argument("--model", default="both", choices=["fc", "cnn", "both"])
    ap.add_argument("--pattern", default=DEFAULT_PATTERN,
                    help="从文件名解析标签的正则（第 1 个捕获组是数字），默认抓孤立单个数字")
    ap.add_argument("--labels", default=None, help="标签表：每行 文件名,标签")
    ap.add_argument("--out", default=None, help="逐张结果写入 CSV")
    ap.add_argument("--show-wrong", type=int, default=5, help="最多列几张判错的，默认 5")
    args = ap.parse_args()

    if args.dir:
        items, skipped = collect_from_dir(Path(args.dir), args.pattern,
                                          Path(args.labels) if args.labels else None)
        src_desc = f"文件夹 {args.dir}"
    else:
        items, skipped = collect_from_mnist(args.mnist, args.seed, args.split)
        src_desc = f"MNIST {args.split} 随机 {len(items)} 张（seed={args.seed}）"

    if not items:
        print("[错误] 没有可用的样本（全部缺标签？试试 --pattern 或 --labels）", file=sys.stderr)
        return 2

    print("═" * 62)
    print(f"数据源 {src_desc}")
    print(f"可用样本 {len(items)} 张" + (f"；因缺标签跳过 {len(skipped)} 张" if skipped else ""))
    if skipped:
        print(f"  跳过的文件：{', '.join(skipped[:5])}{' …' if len(skipped) > 5 else ''}")
    print("═" * 62)
    print(f"{'模型':<5}{'张数':>6}{'正确':>7}{'准确率':>10}")

    models = ["fc", "cnn"] if args.model == "both" else [args.model]
    results = []
    for name in models:
        ckpt = CKPT_DIR / f"{name}_seed42_last.pt"
        if not ckpt.is_file():
            print(f"[错误] 找不到权重：{ckpt}", file=sys.stderr)
            return 2
        model, meta = load_model_from_checkpoint(ckpt)
        preds, confs = run_model(model, items)
        print()
        results.append(report(name, items, preds, confs, per_class=True,
                              show_wrong=args.show_wrong))
        results[-1]["preds"], results[-1]["confs"] = preds, confs
        results[-1]["meta"] = meta

    # 两个模型的对比结论
    if len(results) == 2:
        fc, cnn = results
        gap = (cnn["acc"] - fc["acc"]) * 100
        print("\n" + "─" * 62)
        print(f"FC {fc['acc'] * 100:.2f}%  vs  CNN {cnn['acc'] * 100:.2f}%"
              f"　→　CNN 高 {gap:+.2f} 个百分点（{cnn['n']} 张样本上）")
        if abs(gap) < 0.5:
            print("注意：样本量小时差距会波动，别用几十张的结果去反驳 10000 张的 1.81 个百分点。")

    if args.out:
        out = Path(args.out)
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            header = ["name", "true"] + [f"{r['model']}_pred" for r in results] + \
                     [f"{r['model']}_conf" for r in results]
            w.writerow(header)
            for i, (nm, _, y) in enumerate(items):
                w.writerow([nm, y] + [r["preds"][i] for r in results] +
                           [f"{r['confs'][i]:.4f}" for r in results])
        print(f"逐张结果 → {out}（{len(items)} 行）")
    print("═" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
