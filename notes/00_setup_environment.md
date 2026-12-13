# 阶段 0:准备与环境设置

主训练环境用 **Windows WSL + RTX 4050**,日常轻量练习用 **Mac Mini (M4, MPS)**。
预计耗时 30–60 分钟。

## 0. 先对齐仓库约定

- 依赖统一用 **uv** 管理(不用 conda / venv),Python 固定 **3.12**(仓库里的 `.python-version` 已锁定)。
- 代码就是本仓库。WSL 里建议 clone 到 `~/pytorch-learning`,**不要**放在 `/mnt/c/...` 下——跨文件系统 IO 很慢,训练读写数据会明显变慢。
- 所有命令走 `uv run` / `uv sync`,不要直接调 `python3` 或 `pip`(会绕过 `.venv`)。
- `uv` 目前只装在这台 Mac 上;WSL 里需要按第 3 节单独安装。

## 1. Windows 主机准备

1. 更新 NVIDIA 驱动(Game Ready 或 Studio Driver),然后重启。驱动要支持 CUDA 13.x。
2. PowerShell(管理员)执行:

```powershell
wsl --update
wsl --list --verbose
```

确认发行版是 **VERSION 2**;不是就执行 `wsl --set-version <发行版名> 2`。

3. 还没装 WSL 就:

```powershell
wsl --install -d Ubuntu-24.04
```

## 2. WSL 内基础工具

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential curl wget git
```

不需要装 `python3-pip` / `python3-venv`——环境交给 uv。

## 3. 在 WSL 里装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
```

## 4. 在 WSL 里准备本仓库

```bash
cd ~
git clone git@github.com:mysky528/pytorch-learning.git
cd pytorch-learning
uv python pin 3.12     # 与仓库保持一致
uv sync
```

用 SSH clone 的话,WSL 里要单独生成密钥(和 Mac 上的密钥是两套):

```bash
ssh-keygen -t ed25519 -C "you@example.com"
cat ~/.ssh/id_ed25519.pub
```

把输出贴到 GitHub → Settings → SSH and GPG keys。

## 5. 安装 PyTorch(CUDA 版)

2026-12 核对过的版本:稳定版 **torch 2.15.0**。**Linux 上 PyPI 默认 wheel 就是 CUDA 13.2 构建**(torch 2.15.0 依赖 `cuda-toolkit==13.2.2` 和 `nvidia-*-cu13` 系列),macOS 上默认 wheel 是带 MPS 的版本。

所以两台机器用**同一条命令**,仓库里也只有一份 `pyproject.toml` / `uv.lock`:

```bash
uv add torch
uv add torchvision
```

可选(音频方向再装):

```bash
uv add torchaudio
```

| 包 | 版本 | 说明 |
| --- | --- | --- |
| torch | 2.15.0 | PyPI 默认:Linux = CUDA 13.2 构建,macOS = MPS 构建 |
| torchvision | 0.29.2 | 同上 |
| torchaudio | 2.11.1 | 同上 |

**不要**为了指定 CUDA 版本去加 `--index-url https://download.pytorch.org/whl/cu132`:`uv add --index-url` 会把索引写进 `pyproject.toml` 并锁死,而 `download.pytorch.org` 的 CUDA 索引**没有 macOS wheel**(实测 torch 2.15.0 只有 manylinux/win),Mac 上再 `uv sync` 就找不到可装的包。

确实需要指定 CUDA 版本时(例如驱动只支持 CUDA 12.6,或要用 cu134),二选一:

- 只在 WSL 的虚拟环境里临时装,不写进仓库:`uv pip install torch --index-url https://download.pytorch.org/whl/cu134`
- 或者在 `pyproject.toml` 里按平台区分,让 macOS 走默认索引:

```toml
[tool.uv.sources]
torch = [
  { index = "pytorch-cu134", marker = "sys_platform == 'linux'" },
]

[[tool.uv.index]]
name = "pytorch-cu134"
url = "https://download.pytorch.org/whl/cu134"
explicit = true
```

驱动必须支持对应 CUDA 版本,用 `nvidia-smi` 顶部显示的 CUDA Version 判断。

## 6. 验证 GPU(关键步骤)

```bash
uv run python -c "
import torch
print('PyTorch 版本:', torch.__version__)
print('CUDA 是否可用:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU 名称:', torch.cuda.get_device_name(0))
    print('CUDA 版本:', torch.version.cuda)
    x = torch.rand(3, 3, device='cuda')
    print('测试 tensor 已放到 GPU:', x.device)
"
```

期望结果:

- `CUDA 是否可用: True`
- GPU 名称显示 `NVIDIA GeForce RTX 4050 ...`
- 无报错

也可以直接跑仓库自检脚本:

```bash
uv run scripts/check_env.py
```

## 7. `torch.cuda.is_available()` 是 False 怎么办

按可能性从高到低排查:

1. **Windows 驱动太旧** —— 更新 NVIDIA 驱动后重启。WSL 里装不了驱动,它用的是 Windows 主机的驱动。
2. **装成了 CPU 版** —— CPU 版不会拉 `nvidia-*` 依赖。跑 `uv pip list | grep -E "torch|nvidia"`,或直接看 `torch.version.cuda` 是不是 `None`。
3. **WSL 内核太旧** —— 重新执行 `wsl --update`,然后在 PowerShell 里 `wsl --shutdown` 再进。
4. **GPU 没透传** —— 在 WSL 里跑 `nvidia-smi`;报 `command not found` 说明驱动没正常工作,先回 Windows 确认驱动版本。

## 8. Mac Mini (M4)

不需要 CUDA,用 MPS(Metal)即可。

```bash
git clone git@github.com:mysky528/pytorch-learning.git
cd pytorch-learning
uv sync
```

验证:

```bash
uv run python -c "
import torch
print('torch:', torch.__version__)
print('MPS 可用:', torch.backends.mps.is_available())
x = torch.ones(1, device='mps')
print(x)
"
```

注意:

- MPS 只覆盖常用算子,遇到不支持的算子可能抛 `NotImplementedError`,或者悄悄回退到 CPU(会明显变慢)。
- **不要硬编码 `cuda`**。仓库里 `scripts/check_env.py` 的 `pick_device()` 给了 `cuda → mps → cpu` 的回退写法,自己写脚本时照这个来。

## 9. Git 配置(两台机器都要)

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
```

## 10. 完成清单

- [ ] WSL 里 `nvidia-smi` 能看到 RTX 4050
- [ ] `torch.cuda.is_available()` 是 `True`
- [ ] `uv run scripts/check_env.py` 正常输出
- [ ] Mac 上 `torch.backends.mps.is_available()` 是 `True`
- [ ] 代码和笔记都已提交到 GitHub

全部通过后进入 **阶段 1:Tensors 与基础操作**。
