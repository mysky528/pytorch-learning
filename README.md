# pytorch-learning

程序员级 PyTorch 学习仓库:从零到能独立构建、训练、微调模型,再逐步过渡到 LLM 方向。

- 周期:3–6 个月,每周 8–15 小时可完成核心部分
- 原则:先动手写代码再补理论;小项目驱动;每周固定练习时间
- 进度标准:能独立跑通 数据加载 → 训练 → 保存模型;能解释训练过程中 loss 的变化;能改架构并观察效果

## 目录

| 目录 | 放什么 |
| --- | --- |
| `notebooks/chNN/` | 按章节存放的 Jupyter notebook(`ch00` = 环境自检) |
| `notes/` | Markdown 笔记(按序号命名) |
| `scripts/` | 可直接运行的 `.py` 脚本 |
| `data/` | 数据集(已 gitignore,不入库) |
| `checkpoints/` | 模型权重(已 gitignore,不入库) |

建议按主题给文件加序号前缀,例如 `01_tensors.ipynb`、`02_training_loop.py`,保证顺序稳定。

## 环境

依赖用 [uv](https://docs.astral.sh/uv/) 管理,Python 固定在 3.12。默认走清华 TUNA 镜像(PyPI 直连
在这条网络上只有 ~44 KB/s,torch 的 132 MB wheel 会反复断流;镜像实测 ~25 MB/s)。

```bash
uv sync                        # 按 uv.lock 装好环境
uv add <包>                    # 加运行时依赖
uv add --dev <包>              # 加开发依赖(notebook / lint 工具)
uv run scripts/check_env.py    # 环境自检(打印 torch 版本和当前设备)
uv run ruff check .            # lint
uv run ruff format .           # 格式化
uv run jupyter lab             # 打开 notebook
```

不要直接用 `python3` 或 `pip`——那会绕过 uv 管理的 `.venv`。

当前依赖:运行时 `torch` `numpy` `matplotlib`;开发组 `jupyterlab` `ipykernel` `ruff`。

## 硬件

入门阶段全部在笔记本上跑,脚本里的设备选择要有 CPU 回退,不要硬编码 `cuda`。
需要 GPU 的大实验后面再搬到 Colab Pro / 云 GPU(本地有 GPU 的话也可以)。
