# -*- coding: utf-8 -*-
"""任意手写数字照片 → MNIST 口径 → 预测。

为什么不能直接用 predict.py 的 --invert：
    它只做"反色 + 补成正方形 + 缩放到 28×28"。如果照片是 800×800、数字只占中间一小块，
    补方后整体缩小，数字只剩几个像素，模型必然认错。

MNIST 的原始做法（本脚本照此实现）：
    1. 转灰度
    2. 自动判断极性（白底黑字 → 反色成黑底白字）
    3. 二值化，找出"墨迹"的包围盒
    4. 裁掉大片留白，只留数字
    5. 等比缩放，使长边 = 20 像素（保持长宽比，不压扁）
    6. 粘贴到 28×28 的黑底画布中央
    7. 送进模型

用法
----
    python scripts/predict_photo.py --image 我的字.png
    python scripts/predict_photo.py --image 我的字.png --save-input 处理后.png   # 看模型实际看到的图
    python scripts/predict_photo.py --image 我的字.png --box 100,80,420,400      # 手动指定裁剪框
    python scripts/predict_photo.py --image 我的字.png --model fc                 # 用 FC 对比

退出码：0 成功，2 图片无法处理。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_transform          # noqa: E402
from src.models import load_model_from_checkpoint  # noqa: E402

MNIST = 28          # 目标边长
BOX = 20            # MNIST 里数字占 20×20，四周留 4 像素边


# ---------------------------------------------------------------- 图像处理
def otsu(gray: np.ndarray) -> int:
    """Otsu 阈值：让"墨迹/背景"两类之间的类间方差最大。"""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = hist.sum()
    if total == 0:
        return 127
    idx = np.arange(256)
    w0 = np.cumsum(hist) / total
    w1 = 1.0 - w0
    sum0 = np.cumsum(hist * idx) / total
    mu0 = np.divide(sum0, w0, out=np.zeros_like(sum0), where=w0 > 0)
    mu1 = np.divide(sum0[-1] - sum0, w1, out=np.zeros_like(sum0), where=w1 > 0)
    var = w0 * w1 * (mu0 - mu1) ** 2
    return int(np.argmax(var))


def to_mnist_style(img: Image.Image, box: tuple[int, int, int, int] | None = None
                   ) -> tuple[Image.Image, dict]:
    """把任意手写图变成 MNIST 口径的 28×28 灰度图，并返回处理信息。"""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    info: dict = {"原始尺寸": (img.width, img.height)}

    # ① 极性：白底黑字 → 反色。用"边框像素的中位数"判断背景色，比整体均值稳
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255 - gray
        info["极性"] = "白底黑字 → 已反色"
    else:
        info["极性"] = "黑底白字 → 保持"

    # ② 手动裁剪框
    if box:
        x0, y0, x1, y1 = box
        gray = gray[y0:y1, x0:x1]
        info["手动裁剪"] = (x0, y0, x1, y1)

    # ③ 二值化找墨迹（此时背景应为暗、字为亮）
    thr = otsu(gray)
    ink = gray > max(thr, 30)
    if ink.sum() == 0:
        raise ValueError("图里找不到笔迹（全是背景），检查图片或换 --box 手动裁剪")

    ys, xs = np.nonzero(ink)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    info["墨迹包围盒"] = (int(x0), int(y0), int(x1), int(y1))
    info["墨迹占比"] = f"{ink.mean() * 100:.1f}%"
    crop = gray[y0:y1, x0:x1]

    # ④ 等比缩放到 20×20 的框内（长边 = 20，短边按比例）
    h, w = crop.shape
    scale = BOX / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.LANCZOS))

    # ⑤ 居中粘到 28×28 黑画布
    canvas = np.zeros((MNIST, MNIST), dtype=np.uint8)
    top, left = (MNIST - nh) // 2, (MNIST - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized

    return Image.fromarray(canvas), info


# ---------------------------------------------------------------- 主流程
CKPT_DIR = ROOT / "outputs" / "main_seed42_v1" / "checkpoints"


def run_one(processed: Image.Image, ckpt: Path) -> tuple[int, torch.Tensor, dict]:
    """在同一张处理后图片上跑一个模型，返回 (预测, 概率, 权重元信息)。"""
    model, meta = load_model_from_checkpoint(ckpt)
    x = build_transform()(processed).unsqueeze(0)        # [1,1,28,28]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return int(probs.argmax()), probs, meta


def fmt_top3(probs: torch.Tensor) -> str:
    top = torch.topk(probs, 3)
    return "  ".join(f"{i}={v * 100:.2f}%" for v, i in
                     zip(top.values.tolist(), top.indices.tolist()))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="任意手写数字图片 → MNIST 模型预测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python scripts/predict_photo.py --image 我的字.png\n"
               "  python scripts/predict_photo.py --image 我的字.png --compare   # FC 与 CNN 并排对比\n"
               "  python scripts/predict_photo.py --image 我的字.png --model fc")
    ap.add_argument("--image", required=True, help="待预测图片路径（png/jpg 均可）")
    ap.add_argument("--model", default="cnn", choices=["fc", "cnn"], help="用哪个模型，默认 cnn")
    ap.add_argument("--compare", action="store_true",
                    help="同一张图同时跑 FC 与 CNN 并排对比")
    ap.add_argument("--checkpoint", default=None,
                    help="手动指定权重路径；不给则用 outputs/main_seed42_v1/checkpoints/<model>_seed42_last.pt")
    ap.add_argument("--box", default=None, help="手动裁剪框 x0,y0,x1,y1（自动裁剪失败时用）")
    ap.add_argument("--save-input", default=None, help="把处理后的 28×28 图另存，用于检查")
    args = ap.parse_args()

    p = Path(args.image)
    if not p.is_file():
        print(f"[错误] 找不到图片：{p}", file=sys.stderr)
        return 2

    box = tuple(int(v) for v in args.box.split(",")) if args.box else None
    try:
        processed, info = to_mnist_style(Image.open(p), box=box)
    except Exception as exc:                            # noqa: BLE001
        print(f"[错误] 图片处理失败：{exc}", file=sys.stderr)
        return 2

    if args.save_input:
        processed.save(args.save_input)
        print(f"处理后的 28×28 输入已保存：{args.save_input}")

    print("─" * 50)
    print(f"图片      {p.name}")
    for k, v in info.items():
        print(f"{k:<10}{v}")
    print("─" * 50)

    # 同一张 processed 图，喂给一个或两个模型
    targets = ["fc", "cnn"] if args.compare else [args.model]
    results = []
    for name in targets:
        ckpt = Path(args.checkpoint) if args.checkpoint else CKPT_DIR / f"{name}_seed42_last.pt"
        if not ckpt.is_file():
            print(f"[错误] 找不到权重：{ckpt}", file=sys.stderr)
            return 2
        pred, probs, meta = run_one(processed, ckpt)
        results.append((name, pred, probs, meta))

    if len(results) == 1:
        name, pred, probs, meta = results[0]
        print(f"模型      {meta.get('model')}（seed={meta.get('seed')}, epoch={meta.get('epoch')}）")
        print(f"预测结果：{pred}")
        top = torch.topk(probs, 3)
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {i:<3}{v * 100:>7.2f}%")
        if float(top.values[0]) < 0.60:
            print("提示：最高概率低于 60%，模型很犹豫——这张图可能偏离 MNIST 的书写风格")
    else:
        print(f"{'模型':<6}{'预测':<6}{'最高概率':>10}   前 3 类")
        for name, pred, probs, _ in results:
            print(f"{name.upper():<6}{pred:<6}{float(probs.max()) * 100:>9.2f}%   {fmt_top3(probs)}")
        fc_pred = results[0][1]
        cnn_pred = results[1][1]
        if fc_pred != cnn_pred:
            print(f"\n★ 两者结论不同：FC 判 {fc_pred}，CNN 判 {cnn_pred}。")
            print("  这正是'同一张图、不同结构给出不同答案'的直接证据——")
            print("  可以接着补一句：整体上 FC 97.19%、CNN 99.00%，差距主要来自数字 8。")
        else:
            print(f"\n两者都判 {fc_pred}。这张图区分不出结构差异，")
            print("  若想演示差别，建议换一张 FC 判错、CNN 判对的样本（如测试集索引 233）。")
    print("─" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
