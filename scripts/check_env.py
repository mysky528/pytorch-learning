"""环境自检:确认 uv 环境里的 torch 可用,并看看当前能跑在哪个设备上。

运行:uv run scripts/check_env.py
"""

import sys

import torch


def pick_device() -> torch.device:
    """优先用 GPU,没有就退回 CPU。

    入门阶段所有代码都应该能在笔记本上跑,所以不要硬编码 "cuda"。
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    print(f"python   : {sys.version.split()[0]}")
    print(f"torch    : {torch.__version__}")

    device = pick_device()
    print(f"device   : {device}")

    x = torch.randn(2, 3, device=device)
    print(f"x.shape  : {tuple(x.shape)}")
    print(f"x.mean() : {x.mean().item():.4f}")


if __name__ == "__main__":
    main()
