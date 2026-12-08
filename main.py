"""
Mirror-chain state preparation.

Starting from |0...0>, Grover-type iterations amplify |0>, |1>, ... one after
another; each step amplifies only up to the prescribed amplitude, and the last
iteration is phase-matched so that the step lands exactly on target. The
remaining states keep a uniform amplitude.

Usage:
    1. edit the "input" block at the bottom of this file (n, targets, scale)
    2. python main.py

To see the evolution step by step, uncomment the show_steps(...) call at the end.
"""
from __future__ import annotations

import sys

import numpy as np


# ======================================================================
# 1. Classical planning: 2x2 plane arithmetic, no 2^n state vector
# ======================================================================
def solve_phases(theta, a, tau):
    """Phases (phi, vphi) of the last iteration, so that |k> gets amplitude tau.

    In the plane the state is (cos a, sin a) and |s_k> = (cos theta, sin theta).
    S_k multiplies |k> by e^{i vphi}; R_k is the phase reflection about |s_k>.
    The |k> component is e^{i vphi} u - v (see below); setting its modulus to
    tau gives the phases.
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
        raise RuntimeError(f"no feasible phases for tau={tau:.4g}")
    return best[1], best[2]


def _plane_ops(theta):
    """The two phase reflections in the plane (e1=|s_{k+1}>, e2=|k>)."""
    s = np.array([np.cos(theta), np.sin(theta)], complex)

    def phase_on_k(ph, v):        # S_k: multiply |k> by e^{i ph}
        return v * np.array([1, np.exp(1j * ph)])

    def phase_on_s(ph, v):        # R_k: reflect about |s_k>
        return v - (1 - np.exp(1j * ph)) * s * np.dot(s, v)

    return s, phase_on_k, phase_on_s


def plan_chain(n, targets, scale=1.0):
    """Work out the standard-iteration counts, the tuned phases and the alignment.

    Returns a dict with steps (k / n_std / phi / vphi / tau), fixes and
    full_target.
    """
    N = 1 << n
    t = np.asarray(targets, complex) * scale
    K = len(t)
    if not (1 <= K <= N - 1):
        raise ValueError(f"need 1 <= K <= {N-1}, got K={K}")
    weight = float(np.sum(abs(t) ** 2))
    if weight > 1 - 1e-12:
        raise ValueError(
            f"targets carry probability {weight:.4f} >= 1; nothing left for the tail"
        )
    if np.any(abs(t) < 1e-12):
        raise ValueError("a target amplitude is exactly 0; use 1e-6 instead")

    c = 1.0 + 0j                    # active part = c * |s_k>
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
            raise RuntimeError(f"no feasible phases at step {k} (tau={tau:.4g})")
        steps.append(dict(k=k, n_std=n_std, phi=phi, vphi=vphi, tau=tau))
        settled.append(c * psi[1])
        c = c * psi[0]

    g = np.angle(c)
    fixes = [(k, g + np.angle(t[k]) - np.angle(settled[k])) for k in range(K)]
    tail = np.sqrt((1 - weight) / (N - K))
    full = np.concatenate([t, np.full(N - K, tail, complex)])
    return dict(n=n, N=N, K=K, steps=steps, fixes=fixes, full_target=full)


# ======================================================================
# 2. Qiskit circuit
# ======================================================================
def _add_ctrl(circ, gate, target, ctrls):
    """Append gate on target, controlled on ctrls = {qubit: 0 or 1}."""
    if not ctrls:
        circ.append(gate, [target])
        return
    qs = list(ctrls)
    state = "".join(str(ctrls[q]) for q in reversed(qs))
    circ.append(gate.control(len(qs), ctrl_state=state), qs + [target])


def _phase_on_state(circ, n, k, phi):
    """Multiply the basis state |k> by e^{i phi} (phi = pi flips the sign)."""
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
    """V_M|0> = uniform superposition over [0, M) (Algorithm 1 of the paper)."""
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
    """A_k|0> = |s_k>: uniform superposition over [0, N-k), then flip all bits."""
    from qiskit import QuantumCircuit

    A = QuantumCircuit(n, name=f"A_{k}")
    _uniform_range(A, n, N, N - k)
    for q in range(n):
        A.x(q)
    return A


def _q_circuit(n, A, k, phi, vphi):
    """One iteration Q = R_k(phi) S_k(vphi), with R_k = A S_0 A^dagger."""
    from qiskit import QuantumCircuit

    c = QuantumCircuit(n)
    _phase_on_state(c, n, k, vphi)
    c.compose(A.inverse(), inplace=True)
    _phase_on_state(c, n, 0, phi)
    c.compose(A, inplace=True)
    return c


def build_circuit(n, plan):
    """Turn the plan into a circuit; returns (qc, step_circuits, fix_layer)."""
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
# 3. Run / output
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
        print("n > 12, skipping state-vector verification")
        return qc, None

    from qiskit.quantum_info import Statevector

    sv = Statevector(_h_layer(n))
    unit = np.sqrt(plan["N"])
    for k, n_std, step in step_circuits:
        sv = sv.evolve(step)
        amp = np.abs(sv.data) * unit
        tgt = np.abs(plan["full_target"]) * unit
        if verbose:
            print(f"  step {k}: {n_std} standard + 1 tuned iteration, "
                  f"|{k}> amplitude {amp[k]:.6f} (target {tgt[k]:.6f})")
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
    """Bar plot of the amplitudes after step k, saved as PNG (needs matplotlib)."""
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
    """Print the amplitude of each state step by step, and save figures to figs/."""
    return run(n, targets, scale, verbose=True, plot=True)


# ======================================================================
# Input: edit here, then run `python main.py`
# ======================================================================
n = 10                                                  # number of qubits

# target amplitudes of the first K states, written as sqrt(N) * t_k
# (in units of the initial uniform amplitude 1/sqrt(N))
targets = np.sqrt([200, 100, 50, 30, 20, 30, 40, 30])
scale = 1.0 / np.sqrt(2 ** n)

# you can also give the real amplitudes directly (complex allowed, imaginary
# part with j) by replacing the two lines above with:
# targets = np.array([0.44, 0.31j, -0.22, 0.25 + 0.1j])
# scale = 1.0

if __name__ == "__main__":
    run(n, targets, scale)

    # to follow the evolution step by step, uncomment the next line
    # show_steps(n, targets, scale)
