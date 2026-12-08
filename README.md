# Mirror-chain state preparation

Companion code for the paper *State preparation by Grover-type amplification in
dimension-reducing Hilbert spaces* ([arXiv:2612.11332](https://arxiv.org/abs/2612.11332)).

Starting from |0…0⟩, Grover-type iterations amplify |0⟩, |1⟩, … one after another.
Each step amplifies its basis state only up to the prescribed amplitude, and the
last iteration is phase-matched, so every step lands exactly on target. The
remaining states keep a uniform amplitude.

## Requirements

Python 3.9 or newer:

```bash
pip install -r requirements.txt
```

`requirements.txt` has two lines (numpy, qiskit). Qiskit itself depends on scipy,
rustworkx, stevedore, dill and typing-extensions, which pip installs for you.

## Run

```bash
python main.py
```

This runs the n = 10 example from the paper. It takes about five seconds and
prints an epsilon at the 1e-14 level.

## Changing the parameters

The parameters live in the input block at the bottom of `main.py`; edit them and
run `python main.py` again:

```python
n = 10                                                  # number of qubits
targets = np.sqrt([200, 100, 50, 30, 20, 30, 40, 30])   # sqrt(N) * t_k
scale = 1.0 / np.sqrt(2 ** n)
```

`targets` holds the amplitudes of the first K states (K is the length of the
list); the other N−K states are filled with the uniform amplitude automatically.

The block above uses the paper's convention: amplitudes in units of the initial
uniform amplitude 1/√N, hence `scale = 1/√N`. To give real amplitudes directly:

```python
targets = np.array([0.44, 0.31j, -0.22, 0.25 + 0.1j])
scale = 1.0
```

Complex values are allowed (imaginary part written with `j`). Two constraints:
no amplitude may be exactly zero (use 1e-6 instead), and `sum |t_k|^2` must stay
below 1, since the remaining probability goes to the uniform tail.

## Step-by-step view

Uncomment this line at the end of `main.py`:

```python
# show_steps(n, targets, scale)
```

It prints the amplitude of the relevant basis state after every step (current
value against the target) and saves a bar plot per step to `figs/`. It re-runs
the whole calculation, so it takes about twice as long. The plots need
`pip install matplotlib`; the rest of the code runs without it.

## Output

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

`tau` is the relative amplitude targeted at this step, `m_k` the number of
standard Grover iterations (followed by one tuned iteration), and the last two
lines give the norm distance between the prepared state and the target together
with the fidelity. An epsilon of 1e-14 is the double-precision limit.

## Files

`main.py` contains all the code; it is not split into modules. `LICENSE` is MIT.

## Citation

If you use this code, please cite arXiv:2612.11332.
