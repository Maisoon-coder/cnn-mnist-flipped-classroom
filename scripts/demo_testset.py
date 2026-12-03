# -*- coding: utf-8 -*-
"""现场演示：用「手写数字测试集」500 张跑准确率（组员 4）。

默认读取桌面测试集里的 digits_28x28.npz（已按 MNIST 规范处理：黑底白字、居中、20px），
输入分布与训练一致，是最公平的一次评测。

用法
----
    python scripts/demo_testset.py                       # 默认读桌面测试集
    python scripts/demo_testset.py --set "D:\\我的测试集"  # 换路径
    python scripts/demo_testset.py --model cnn            # 只跑一个模型
    python scripts/demo_testset.py --show 8               # 多列几个判错的

输出：两个模型的准确率、每类准确率、判错样例。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import load_model_from_checkpoint   # noqa: E402

CKPT_DIR = ROOT / "outputs" / "main_seed42_v1" / "checkpoints"
DEFAULT_SET = Path.home() / "Desktop" / "手写数字测试集"
MEAN, STD = 0.1307, 0.3081


def load_set(set_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """优先读 digits_28x28.npz；没有就从 images_28x28/*.png 逐张读（文件名 <序号>_<标签>.png）。"""
    npz = set_dir / "digits_28x28.npz"
    if npz.is_file():
        d = np.load(npz)
        return d["images"], d["labels"]

    from PIL import Image
    files = sorted((set_dir / "images_28x28").glob("*.png"))
    if not files:
        raise SystemExit(f"[错误] {set_dir} 下既没有 digits_28x28.npz，也没有 images_28x28/*.png")
    X = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.uint8) for p in files])
    y = np.array([int(p.stem.split("_")[-1]) for p in files])
    return X, y


def to_tensor(X: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(X.astype("float32") / 255.0).unsqueeze(1)   # (N,1,28,28)
    return (x - MEAN) / STD


def main() -> int:
    ap = argparse.ArgumentParser(description="用 500 张测试集跑准确率")
    ap.add_argument("--set", default=str(DEFAULT_SET), help="测试集目录")
    ap.add_argument("--model", default="both", choices=["fc", "cnn", "both"])
    ap.add_argument("--show", type=int, default=5, help="列出前几张判错的")
    args = ap.parse_args()

    set_dir = Path(args.set)
    X, y = load_set(set_dir)
    print("═" * 58)
    print(f"测试集  {set_dir}")
    print(f"样本数  {len(y)} 张（0—9 各 {len(y) // 10} 张）　图片尺寸 {X.shape[1]}×{X.shape[2]}")
    print("═" * 58)

    x = to_tensor(X)
    names = ["fc", "cnn"] if args.model == "both" else [args.model]
    summary = []

    for name in names:
        ckpt = CKPT_DIR / f"{name}_seed42_last.pt"
        if not ckpt.is_file():
            print(f"[错误] 找不到权重：{ckpt}", file=sys.stderr)
            return 2
        model, meta = load_model_from_checkpoint(ckpt)
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)
            pred = probs.argmax(1).numpy()
            conf = probs.max(1).values.numpy()

        correct = int((pred == y).sum())
        acc = correct / len(y)
        summary.append((name, correct, acc))

        print(f"\n【{name.upper()}】准确率 {acc * 100:.2f}%　（{correct}/{len(y)}）"
              f"　权重：seed={meta.get('seed')}, epoch={meta.get('epoch')}")
        per = []
        for c in range(10):
            m = y == c
            per.append(f"{c}:{(pred[m] == c).mean() * 100:.0f}%")
        print("  每类：" + "  ".join(per))

        wrong = np.where(pred != y)[0]
        if len(wrong) == 0:
            print("  没有判错的样本")
        else:
            print(f"  判错 {len(wrong)} 张，前 {min(args.show, len(wrong))} 张：")
            for i in wrong[:args.show]:
                print(f"    第 {i + 1:>3} 张  真实 {y[i]}  预测 {pred[i]}  置信度 {conf[i] * 100:.1f}%")

    if len(summary) == 2:
        fc, cnn = summary[0], summary[1]
        print("\n" + "─" * 58)
        print(f"FC {fc[2] * 100:.2f}%　vs　CNN {cnn[2] * 100:.2f}%"
              f"　→　CNN 高 {(cnn[2] - fc[2]) * 100:+.2f} 个百分点")
        print("─" * 58)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
