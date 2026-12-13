# 阶段 1:PyTorch 核心基础

目标:掌握 **Tensors、自动微分(Autograd)、`nn.Module` 模型定义、完整训练循环** 这四块。
完成后就能独立写出简单的训练代码。

前置:环境已按 [`00_setup_environment.md`](00_setup_environment.md) 配好。
运行方式二选一:

```bash
uv run python 脚本.py      # 直接跑脚本
uv run jupyter lab         # 在 notebook 里练
```

> 本文所有代码都在本仓库环境里实跑过,输出是真实结果。设备选择统一用
> `cuda → mps → cpu` 的回退写法(和 `scripts/check_env.py` 一致),不写死 `.cuda()`,
> 这样同一份代码在 WSL + RTX 4050 和这台 Mac 上都能跑。

---

## 1. Tensors——最基础也最重要

张量就是**多维数组**,是所有数据(输入、权重、输出、梯度)的载体。

| 维度 | 名称 | 形状示例 | 实际含义 |
| --- | --- | --- | --- |
| 0D | 标量 | `()` | 单个数字 |
| 1D | 向量 | `(3,)` | 一列特征 |
| 2D | 矩阵 | `(2, 3)` | 批量数据 / 权重矩阵 |
| 3D | 立方体 | `(2, 3, 4)` | 序列数据、图像通道等 |
| 4D | — | `(N, C, H, W)` | 图像批次(最常见) |

### 1.1 创建与常用操作

```python
import torch

# 创建
x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
print(x.shape)          # torch.Size([2, 3])
print(x.dtype)          # torch.float32
print(x.device)         # cpu / mps:0 / cuda:0

y = torch.randn(2, 3)   # 标准正态分布
z = torch.zeros(2, 3)
w = torch.ones(2, 3)

# 矩阵乘法(非常重要)
a = torch.randn(2, 3)
b = torch.randn(3, 4)
c = a @ b               # 等价于 torch.matmul(a, b)
print(c.shape)          # [2, 4]
```

本机实测输出:

```
x.shape torch.Size([2, 3]) | dtype torch.float32 | device cpu
a@b -> (2, 4)
```

### 1.2 形状变换:view / reshape / unsqueeze / squeeze

```python
print(x.view(3, 2).shape)          # (3, 2)   要求内存连续
print(x.reshape(3, 2).shape)        # (3, 2)   内存不连续也能用,更保险
print(x.unsqueeze(0).shape)        # (1, 2, 3) 加一维
print(x.squeeze().shape)           # (2, 3)   ← 注意:没有 size=1 的维度,所以不变
print(torch.randn(1, 2, 3).squeeze().shape)   # (2, 3)
```

- `view` 只改"怎么读",不复制数据;对非连续张量会直接报错,所以实际写代码优先用 `reshape`。
- `unsqueeze(dim)` 在 `dim` 位置插一个长度 1 的维度;`squeeze(dim)` 去掉长度为 1 的维度。
  **`squeeze()` 不指定维度时,只在真的有 size=1 的维度上才生效**,`(2, 3)` 上调用什么都不会发生。

### 1.3 练习任务

1. 创建形状为 `(4, 28, 28)` 的随机张量(4 张 28×28 **灰度图**),展平成 `(4, 784)`,再还原回去。
2. 再创建形状为 `(4, 3, 28, 28)` 的随机张量(4 张 28×28 **RGB 图**),展平后是多少?还原回去。

```python
img = torch.randn(4, 28, 28)
flat = img.reshape(4, -1)            # (4, 784)
back = flat.reshape(4, 28, 28)
print(flat.shape, torch.equal(img, back))   # True

rgb = torch.randn(4, 3, 28, 28)
print(rgb.reshape(4, -1).shape)      # (4, 2352)  ← 不是 784:3 × 28 × 28 = 2352
```

`reshape(4, -1)` 里的 `-1` 表示"这一维你自己算",是展平最省事的写法。

---

## 2. 自动微分(Autograd)——理解反向传播的关键

PyTorch 最大的优势之一就是**动态计算图 + 自动求导**:设置 `requires_grad=True` 后,
所有操作都会被记录成计算图,`backward()` 沿图反向求梯度。

```python
x = torch.tensor(2.0, requires_grad=True)
y = (x + 2) * 3
y.backward()                # 反向传播
print(x.grad)               # tensor(3.)  即 ∂y/∂x = 3
```

- **前向**:从输入算出结果,顺便搭出计算图。
- **反向**:从 loss 出发,沿计算图往回传梯度(链式法则)。
- `x.grad` 存的就是 ∂loss/∂x。

### 2.1 带参数的例子(自己手算一遍再跑)

`w = 1.5`, `b = 0.5`, `x = 2.0`,真实值 `y = 4.0`:

- `y_pred = w·x + b = 3.5`
- `loss = (y_pred - 4)² = 0.25`
- `∂loss/∂w = 2(y_pred - 4)·x = 2(-0.5)·2 = -2`
- `∂loss/∂b = 2(y_pred - 4)·1 = -1`

```python
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
x = torch.tensor(2.0)

y_pred = w * x + b
loss = (y_pred - 4.0) ** 2

loss.backward()
print(y_pred.item(), loss.item(), w.grad, b.grad)
# 3.5 0.25 tensor(-2.) tensor(-1.)   ← 与手算一致
```

### 2.2 梯度会累积(训练循环里必须清零)

```python
p = torch.tensor(1.0, requires_grad=True)
(p * 2).backward()
print(p.grad)      # tensor(2.)
(p * 2).backward()
print(p.grad)      # tensor(4.)  ← 累加了,不是覆盖!
```

所以训练循环里固定三步走:`optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`。

### 2.3 不需要梯度时

```python
with torch.no_grad():          # 块内的运算不建图、不存梯度
    y_no_grad = w * x

y_detached = (w * x).detach()  # 从计算图里摘出来,梯度到此为止
```

推理(evaluation)和保存中间结果时用得上。

---

## 3. `nn.Module` 与完整训练循环(最核心技能)

### 3.1 模型定义

```python
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)     # 输入 1 维,输出 1 维

    def forward(self, x):
        return self.linear(x)

model = SimpleModel()
print(model)          # 会打印出 Linear(in_features=1, out_features=1, bias=True)
```

`nn.Module` 帮你做好了三件事:注册参数(`model.parameters()`)、切换设备
(`model.to(device)`)、切换训练/推理模式(`model.train()` / `model.eval()`)。

### 3.2 标准训练循环模板

```python
import torch
import torch.nn as nn
import torch.optim as optim


def pick_device() -> torch.device:
    """cuda → mps → cpu,不写死设备,换机器也能跑。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


torch.manual_seed(0)                      # 固定随机种子,结果可复现
device = pick_device()

# 1. 定义模型
model = SimpleModel().to(device)

# 2. 损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 3. 假数据:y = 3x + 2 + 噪声
x = torch.randn(100, 1)
y = 3 * x + 2 + 0.1 * torch.randn(100, 1)
x, y = x.to(device), y.to(device)

# 4. 训练循环
for epoch in range(100):
    # 前向
    y_pred = model(x)
    loss = criterion(y_pred, y)

    # 反向
    optimizer.zero_grad()      # 清空上一轮累积的梯度
    loss.backward()            # 计算梯度
    optimizer.step()           # 更新参数

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

实测(`lr=0.1`,本机 MPS,`torch.manual_seed(0)`):

```
Epoch  20, Loss: 0.0125
Epoch  40, Loss: 0.0107
Epoch  60, Loss: 0.0107
Epoch  80, Loss: 0.0107
Epoch 100, Loss: 0.0107
```

学到的参数 `w = 2.9975`、`b = 2.009`,已经逼近真实的 `y = 3x + 2`。

注意 loss **不是**降到 0 就停住,而是稳定在 **0.0107** 左右:数据里人为加了 `0.1 * randn` 的噪声,
噪声方差就是 `0.1² = 0.01`,MSE 收敛到噪声水平是**正常且正确**的现象(模型没法预测随机噪声)。
以后看到 loss 停在一个非零值,先想想"这个值是不是噪声地板"。

### 3.3 换学习率观察效果(动手改一改)

同样的数据、同样的 100 个 epoch,只改 `lr`:

| lr | 最终 loss | 学到的 w | 学到的 b | 现象 |
| --- | --- | --- | --- | --- |
| 0.001 | 8.0057 | 0.567 | 0.884 | 太慢,100 轮基本没动 |
| 0.01 | 0.1638 | 2.628 | 1.941 | 偏慢,还没收敛到噪声地板 |
| 0.1 | 0.0107 | 2.997 | 2.009 | 合适,20 轮就收敛 |
| 0.5 | 0.0107 | 2.997 | 2.009 | 仍然收敛 |
| 1.0 | 1.8e24 | -1.13e12 | -1.20e12 | **发散**,步子太大直接冲飞 |

结论:学习率决定"走多远"。太小学不动,太大直接发散(在大 batch / Adam 下能容忍更大,
但先用 SGD 感受一下最直观)。试着自己把 lr 改成 0.5、1.0 各跑一遍,看看 loss 曲线怎么变。

### 3.4 顺手验证一下 loss 的量级

- 第 1 轮之后的 loss 是 **12.49**,和目标数据 `y` 的方差(8.67)同量级——这是"模型还没学到东西"
  时的正常水平。
- loss 下降 = 模型预测整体更接近真实值;如果 loss 卡住不动,先查学习率和梯度是否清零。
- 收敛后的 loss 落在噪声地板(0.01)附近,说明模型已经把能学的都学到了。

---

## 4. 本阶段练习清单

1. **Tensor 基础**:完成 1.3 的两个展平/还原练习,说清 `(4, 28, 28)` 和 `(4, 3, 28, 28)` 展平后各是多少。
2. **Autograd**:手算一个函数的导数(比如 `y = 3x² + 2x`),用 `backward()` 验证一致。
3. **梯度累积**:复现 2.2,解释为什么训练循环里 `zero_grad()` 不能少。
4. **完整训练**:跑通 3.2,把 `lr` 分别改成 `0.001 / 0.1 / 1.0`,记录 loss 曲线差异。
5. **挑战题(可选)**:把线性回归改成二维输入(`nn.Linear(2, 1)`),自己生成 `y = 3x₁ - 2x₂ + 1` 的数据训练。

## 5. 自测(答不上来就回去看对应小节)

- `view` 和 `reshape` 的区别是什么?什么时候必须用 `reshape`?
- 为什么 `x.squeeze()` 对 `(2, 3)` 没用?
- `y.backward()` 之后 `x.grad` 里存的是什么?多次 `backward()` 会发生什么?
- `optimizer.zero_grad()` 放在 `backward()` 之前还是之后?为什么?
- loss 从 5 降到 0.01,说明模型学到了什么?如果 loss 一直不降,你会先查哪三件事?
- 把 `nn.Linear(1, 1)` 换成 `nn.Linear(2, 1)`,模型的哪些地方要改?

全部能答上来,就可以进 **阶段 2:经典神经网络(MLP + CNN)**。
