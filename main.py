"""
镜链态制备（mirror chain）

从 |0...0> 出发，用 Grover 迭代逐个放大 |0>, |1>, ...，每步只放大到指定振幅，
最后一次迭代用相位匹配做到精确，剩下的态保持等幅。

用法：
    1. 改文件最下面的「输入区」（n、targets、scale）
    2. python main.py

想看每一步的演化，把末尾 show_steps(...) 那一行的注释去掉。
"""
from __future__ import annotations

import sys

import numpy as np


# ======================================================================
# 1. 经典规划：只在二维平面里算，不需要 2^n 的态矢量
# ======================================================================
def solve_phases(theta, a, tau):
    """求最后一次迭代的两个相位 (phi, vphi)，使 |k> 上的振幅恰为 tau。

    平面里状态是 (cos a, sin a)，|s_k> = (cos θ, sin θ)。
    S_k 把 |k> 乘上 e^{i vphi}，R_k 是绕 |s_k> 的相位反射。
    |k> 分量 = e^{i vphi} u - v（u, v 见下），令其模长 = tau 解出相位。
    """
    st, ct = np.sin(theta), np.cos(theta)
    best = None
    for phi in np.linspace(-np.pi, np.pi, 4001):
        y = 1 - np.exp(1j * phi)
        u = np.sin(a) * (1 - y * st ** 2)
        v = y * st * ct * np.cos(a)
        au, av = abs(u), abs(v)
        if au < 1e-14 or av < 1e-14:
            continue
        cv = (au ** 2 + av ** 2 - tau ** 2) / (2 * au * av)
        if abs(cv) <= 1 and (best is None or abs(cv) < best[0]):
            best = (abs(cv), phi, np.angle(v) - np.angle(u) + np.arccos(cv))
    if best is None:
        raise RuntimeError(f"tau={tau:.4g} 找不到可行相位")
    return best[1], best[2]


def _plane_ops(theta):
    """二维平面 (e1=|s_{k+1}>, e2=|k>) 下的两个相位反射。"""
    s = np.array([np.cos(theta), np.sin(theta)], complex)

    def phase_on_k(ph, v):        # S_k：|k> 乘 e^{i ph}
        return v * np.array([1, np.exp(1j * ph)])

    def phase_on_s(ph, v):        # R_k：绕 |s_k> 反射
        return v - (1 - np.exp(1j * ph)) * s * np.dot(s, v)

    return s, phase_on_k, phase_on_s


def plan_chain(n, targets, scale=1.0):
    """算出每一步要几次标准 Grover、最后两个相位、以及收尾的相位对齐。

    返回 dict：steps（每步 k / n_std / phi / vphi / tau）、fixes、full_target。
    """
    N = 1 << n
    t = np.asarray(targets, complex) * scale
    K = len(t)
    if not (1 <= K <= N - 1):
        raise ValueError(f"需要 1 <= K <= {N-1}，现在 K={K}")
    weight = float(np.sum(abs(t) ** 2))
    if weight > 1 - 1e-12:
        raise ValueError(f"目标态总概率 {weight:.4f} >= 1，剩余态没有概率可分")
    if np.any(abs(t) < 1e-12):
        raise ValueError("目标振幅不能恰好为 0（可改成 1e-6）")

    c = 1.0 + 0j                    # 活跃部分 = c·|s_k>
    steps, settled = [], []
    for k in range(K):
        theta = np.arcsin(1 / np.sqrt(N - k))
        tau = min(abs(t[k]) / abs(c), 1.0)
        s, phase_on_k, phase_on_s = _plane_ops(theta)
        n0 = max(0, int(round(np.arcsin(tau) / (2 * theta) - 1)))
        done = False
        for n_std in [n0, n0 + 1, max(0, n0 - 1), n0 + 2, max(0, n0 - 2)]:
            psi = s.copy()
            for _ in range(n_std):
                psi = phase_on_s(np.pi, phase_on_k(np.pi, psi))
            a = np.arcsin(min(1.0, abs(psi[1])))
            try:
                phi, vphi = solve_phases(theta, a, tau)
            except RuntimeError:
                continue
            psi = phase_on_s(phi, phase_on_k(vphi, psi))
            if abs(abs(psi[1]) - tau) < 1e-9:
                done = True
                break
        if not done:
            raise RuntimeError(f"第 {k} 步找不到可行相位（tau={tau:.4g}）")
        steps.append(dict(k=k, n_std=n_std, phi=phi, vphi=vphi, tau=tau))
        settled.append(c * psi[1])
        c = c * psi[0]

    g = np.angle(c)
    fixes = [(k, g + np.angle(t[k]) - np.angle(settled[k])) for k in range(K)]
    tail = np.sqrt((1 - weight) / (N - K))
    full = np.concatenate([t, np.full(N - K, tail, complex)])
    return dict(n=n, N=N, K=K, steps=steps, fixes=fixes, full_target=full)


# ======================================================================
# 2. Qiskit 电路
# ======================================================================
def _add_ctrl(circ, gate, target, ctrls):
    """把 gate 加在 target 上，控制位是 ctrls = {qubit: 0 或 1}。"""
    if not ctrls:
        circ.append(gate, [target])
        return
    qs = list(ctrls)
    state = "".join(str(ctrls[q]) for q in reversed(qs))
    circ.append(gate.control(len(qs), ctrl_state=state), qs + [target])


def _phase_on_state(circ, n, k, phi):
    """给基态 |k> 乘 e^{i phi}（phi=π 就是翻符号）。"""
    from qiskit.circuit.library import MCPhaseGate

    zeros = [q for q in range(n) if not (k >> q) & 1]
    for q in zeros:
        circ.x(q)
    if n == 1:
        circ.p(phi, 0)
    else:
        circ.append(MCPhaseGate(phi, n - 1), list(range(1, n)) + [0])
    for q in zeros:
        circ.x(q)


def _uniform_range(circ, n, N, M):
    """V_M|0> = [0, M) 上的均匀叠加（论文算法 1）。"""
    from qiskit.circuit.library import HGate, RYGate

    if M == N:
        for q in range(n):
            circ.h(q)
        return
    ctrl, rem = {}, M
    while rem > 0:
        p = rem.bit_length() - 1
        rem2 = rem - (1 << p)
        if rem2 == 0:
            for q in range(p):
                _add_ctrl(circ, HGate(), q, ctrl)
            break
        _add_ctrl(circ, RYGate(2 * np.arcsin(np.sqrt(rem2 / rem))), p, ctrl)
        c0 = dict(ctrl)
        c0[p] = 0
        for q in range(p):
            _add_ctrl(circ, HGate(), q, c0)
        ctrl[p] = 1
        rem = rem2


def _a_circuit(n, N, k):
    """A_k|0> = |s_k>：先做 [0, N-k) 的均匀叠加，再整体翻转比特。"""
    from qiskit import QuantumCircuit

    A = QuantumCircuit(n, name=f"A_{k}")
    _uniform_range(A, n, N, N - k)
    for q in range(n):
        A.x(q)
    return A


def _q_circuit(n, A, k, phi, vphi):
    """一次迭代 Q = R_k(phi)·S_k(vphi)，其中 R_k = A·S_0·A†。"""
    from qiskit import QuantumCircuit

    c = QuantumCircuit(n)
    _phase_on_state(c, n, k, vphi)
    c.compose(A.inverse(), inplace=True)
    _phase_on_state(c, n, 0, phi)
    c.compose(A, inplace=True)
    return c


def build_circuit(n, plan):
    """把计划翻译成电路，返回 (qc, step_circuits, fix_layer)。"""
    from qiskit import QuantumCircuit

    N = plan["N"]
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)

    step_circuits = []
    for st in plan["steps"]:
        k, n_std = st["k"], st["n_std"]
        A = _a_circuit(n, N, k)
        step = QuantumCircuit(n)
        for _ in range(n_std):
            step.compose(_q_circuit(n, A, k, np.pi, np.pi), inplace=True)
        step.compose(_q_circuit(n, A, k, st["phi"], st["vphi"]), inplace=True)
        qc.compose(step, inplace=True)
        step_circuits.append((k, n_std, step))

    fix = QuantumCircuit(n)
    for k, ang in plan["fixes"]:
        _phase_on_state(fix, n, k, ang)
    qc.compose(fix, inplace=True)
    return qc, step_circuits, fix


# ======================================================================
# 3. 运行 / 输出
# ======================================================================
def print_schedule(plan):
    print(f"n={plan['n']}  N={plan['N']}  K={plan['K']}")
    print(f"{'step':>4} {'tau':>8} {'m_k':>4} {'phi/pi':>8} {'vphi/pi':>8}")
    for st in plan["steps"]:
        print(f"{st['k']:>4} {st['tau']:>8.4f} {st['n_std']:>4} "
              f"{st['phi'] / np.pi:>8.3f} {st['vphi'] / np.pi:>8.3f}")
    total = sum(st["n_std"] + 1 for st in plan["steps"])
    print(f"iterations: {total}")


def run(n, targets, scale=1.0, verify=True, verbose=False, plot=False):
    plan = plan_chain(n, targets, scale)
    print_schedule(plan)
    qc, step_circuits, fix = build_circuit(n, plan)
    print(f"circuit: {qc.num_qubits} qubits, {qc.size()} ops, depth {qc.depth()}")

    if not verify:
        return qc, None
    if n > 12:
        print("n > 12, skip statevector verification")
        return qc, None

    from qiskit.quantum_info import Statevector

    sv = Statevector(_h_layer(n))
    unit = np.sqrt(plan["N"])
    for k, n_std, step in step_circuits:
        sv = sv.evolve(step)
        amp = np.abs(sv.data) * unit
        tgt = np.abs(plan["full_target"]) * unit
        if verbose:
            print(f"  step {k}: {n_std} 次标准 + 1 次调相，"
                  f"|{k}> 振幅 {amp[k]:.6f}（目标 {tgt[k]:.6f}）")
        if plot:
            plot_step(k, amp, tgt)
    sv = sv.evolve(fix)

    psi, norm = sv.data, np.linalg.norm(sv.data)
    psi = psi / norm
    ov = np.vdot(plan["full_target"], psi)
    eps = np.linalg.norm(psi * np.exp(-1j * np.angle(ov)) - plan["full_target"])
    print(f"epsilon: {eps:.2e}")
    print(f"fidelity: {abs(ov) ** 2:.12f}")
    return qc, dict(plan=plan, epsilon=eps, fidelity=abs(ov) ** 2)


def plot_step(k, amp, tgt, out_dir="figs"):
    """把第 k 步之后的振幅画成柱状图，存成 PNG。需要 matplotlib。"""
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = min(len(amp), max(k + 4, 12))
    idx = np.arange(m)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(idx, amp[:m],
           color=["tab:green" if i < k else "tab:red" if i == k else "tab:blue"
                  for i in idx])
    ax.scatter(idx, tgt[:m], marker="_", s=200, color="k", label="target")
    ax.set_xlabel("basis state")
    ax.set_ylabel("|amplitude| x sqrt(N)")
    ax.set_title(f"after step k={k}")
    ax.legend()
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"step_{k:02d}.png"), dpi=130)
    plt.close(fig)


def _h_layer(n):
    from qiskit import QuantumCircuit

    c = QuantumCircuit(n)
    for q in range(n):
        c.h(q)
    return c


def show_steps(n, targets, scale=1.0):
    """逐步打印每个态的振幅，并把每一步的图画到 figs/。"""
    return run(n, targets, scale, verbose=True, plot=True)


# ======================================================================
# 输入区：改这里，然后 python main.py
# ======================================================================
n = 10                                                  # qubit 数

# 前 K 个态的目标振幅，写成 √N·t_k（以初始均匀振幅 1/√N 为单位）
targets = np.sqrt([200, 100, 50, 30, 20, 30, 40, 30])
scale = 1.0 / np.sqrt(2 ** n)

# 也可以直接给真实振幅（可以是复数，虚部用 j），把上面两行换成：
# targets = np.array([0.44, 0.31j, -0.22, 0.25 + 0.1j])
# scale = 1.0

if __name__ == "__main__":
    run(n, targets, scale)

    # 想看每一步的演化：取消下面这行的注释
    # show_steps(n, targets, scale)
