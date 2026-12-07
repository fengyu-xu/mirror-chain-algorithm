# 镜链态制备

论文《State preparation by Grover-type amplification in dimension-reducing
Hilbert spaces》的配套代码。

从 |0…0⟩ 出发，用 Grover 迭代逐个放大 |0⟩, |1⟩, …，每一步只放大到指定振幅，
最后一次迭代用相位匹配做到精确，剩下的态保持等幅。

## 环境

Python 3.9 以上：

```bash
pip install -r requirements.txt
```

requirements.txt 只有两行（numpy、qiskit）。qiskit 还依赖 scipy、rustworkx、
stevedore、dill、typing-extensions，pip 会自动装。

## 运行

```bash
python main.py
```

默认跑论文里 n=10 的例子，5 秒左右，最后打印的 epsilon 在 1e-14 量级。

## 改参数

参数都写在 `main.py` 最下面的输入区，改完直接 `python main.py`：

```python
n = 10                                                  # qubit 数
targets = np.sqrt([200, 100, 50, 30, 20, 30, 40, 30])   # √N·t_k
scale = 1.0 / np.sqrt(2 ** n)
```

`targets` 是前 K 个态的目标振幅，K 就是列表长度；剩下 N−K 个态程序自动补成等幅。

上面写的是“以初始均匀振幅 1/√N 为单位”（论文的记法），所以 `scale = 1/√N`。
如果想直接给真实振幅，就换成：

```python
targets = np.array([0.44, 0.31j, -0.22, 0.25 + 0.1j])
scale = 1.0
```

可以是复数，虚部用 `j`。注意两个限制：振幅不能恰好为 0（用 1e-6 代替），
且 `Σ|t_k|²` 要小于 1，剩下的概率留给等幅的尾巴。

## 分步查看

在 `main.py` 末尾把这一行的注释去掉：

```python
# show_steps(n, targets, scale)
```

就会在每一步之后打印对应基态的振幅（当前值 / 目标值），并把每一步的柱状图
存到 `figs/`。它会重算一遍，所以时间翻倍。画图需要 `pip install matplotlib`，
不装也不影响前面的正常运行。

## 输出

```
n=10  N=1024  K=8
step      tau  m_k   phi/pi  vphi/pi
   0   0.4419    6   -1.000    0.798
   ...
iterations: 35
circuit: 10 qubits, 5260 ops, depth 3209
epsilon: 6.75e-14
fidelity: 1.000000000000
```

`tau` 是这一步要放的相对振幅，`m_k` 是标准 Grover 迭代次数（之后还有 1 次调相
迭代），最后两行是制备态与目标态的范数误差和保真度。1e-14 就是双精度极限。

## 文件

`main.py` 是全部代码，没有拆成多个模块。`LICENSE` 为 MIT。
