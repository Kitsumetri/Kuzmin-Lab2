import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import cvxpy as cp

warnings.filterwarnings("ignore")

ALPHA = 0.01
EPS = 0.01
RADIUS = 10.0
KAPPA_LO, KAPPA_HI = 10.0, 1000.0
SEED = 2281337
E_MAIN = 100
S_MAIN = 100
MAX_ITER = 5_000
N_VALUES = list(range(10, 101, 10))
BATCH_LABELS = ("1", "n/10", "n/5", "n/2", "n")
WORKERS = 12


def make_A(n, m, kappa_A, rng):
    U, _ = np.linalg.qr(rng.normal(size=(m, m)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.logspace(0.0, -0.5 * np.log10(kappa_A), m)
    return (U * s) @ V[:m, :]


def solve_socp(Ae, be, ae, alpha):
    m, n = Ae.shape
    x = cp.Variable(n)
    r = Ae @ x - be
    obj = cp.sum(cp.norm(cp.vstack([np.ones(m), r]), 2, axis=0) - 1) \
          + alpha / 2 * cp.sum_squares(x - ae)
    prob = cp.Problem(cp.Minimize(obj))
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-10, max_iters=200000)
    if prob.status not in ("optimal", "optimal_inaccurate") or x.value is None:
        raise RuntimeError(f"CVXPY failed: status={prob.status}")
    return np.asarray(x.value).ravel()


def residual(A, b, X):
    return np.einsum("emn,esn->esm", A, X, optimize=True) - b[:, None, :]


def fval(A, b, a, alpha, X):
    R = residual(A, b, X)
    return np.sum(np.sqrt(1.0 + R * R) - 1.0, axis=2) \
           + 0.5 * alpha * np.sum((X - a[:, None, :]) ** 2, axis=2)


def grad(A, b, a, alpha, X):
    R = residual(A, b, X)
    return np.einsum("emn,esm->esn", A, R / np.sqrt(1.0 + R * R),
                     optimize=True) + alpha * (X - a[:, None, :])


def make_data(n, m, E, alpha, kappa_lo=KAPPA_LO, kappa_hi=KAPPA_HI, seed=0):
    rng = np.random.default_rng(seed)
    A = np.empty((E, m, n))
    kappas = np.exp(rng.uniform(np.log(kappa_lo), np.log(kappa_hi), size=E))
    for e in range(E):
        A[e] = make_A(n, m, kappas[e], rng)
    x_true = rng.normal(size=(E, n))
    a = x_true + 0.5 * rng.normal(size=(E, n))
    b = np.einsum("emn,en->em", A, x_true, optimize=True)
    xs = np.empty_like(a)
    fs = np.empty(E)
    for e in range(E):
        xs[e] = solve_socp(A[e], b[e], a[e], alpha)
        fs[e] = fval(A[e:e+1], b[e:e+1], a[e:e+1], alpha, xs[e][None, None, :])[0, 0]
    return A, a, b, xs, fs, kappas


def make_starts(xs, S, radius, rng):
    E, n = xs.shape
    d = rng.normal(size=(E, S, n))
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    return xs[:, None, :] + radius * d


def stoch_grad(A, b, a, alpha, X, indices):
    E, m, _ = A.shape
    batch_size = indices.shape[-1]
    G = np.empty(X.shape, dtype=float)
    for e in range(E):
        indices_e = indices[e]
        A_batch = A[e, indices_e]
        r = np.einsum("sbn,sn->sb", A_batch, X[e], optimize=True)
        r -= b[e, indices_e]
        w = r / np.sqrt(1.0 + r * r)
        G[e] = (m / batch_size) * np.einsum("sbn,sb->sn", A_batch, w, optimize=True)
    return G + alpha * (X - a[:, None, :])


def make_batch_sampler(M, seed=SEED):
    rng = np.random.default_rng(seed)
    def sample(E, S, batch):
        return rng.integers(0, M, size=(E, S, batch))
    return sample


def lcm_params(L, mu):
    lam = np.sqrt(mu / L)
    eta = 1.0 / L
    gamma = 1.0 / (mu + lam * L)
    beta = lam * L * gamma
    return lam, eta, gamma, beta


def run_lcm_stoch(A, b, a, xs, fs, alpha, X0, batch, seed=SEED, eps=EPS,
                  max_iter=50000, record=False):
    E, S, n = X0.shape
    M = A.shape[1]
    L, mu = 1.0 + alpha, alpha
    kappa = L / mu
    lam, eta0, gamma0, beta = lcm_params(L, mu)
    X, Y, Z = X0.copy(), X0.copy(), X0.copy()
    sample = make_batch_sampler(M, seed)
    active = np.ones((E, S), bool)
    it = np.zeros((E, S), int)
    fb = np.full((E, S), np.inf)
    hist = []
    h = 1 / (2 * L)
    for k in range(max_iter):
        if not active.any():
            break
        indices = sample(E, S, batch)
        G = stoch_grad(A, b, a, alpha, X, indices)
        Ynew = X - h * G
        Z = beta * Z + (1.0 - beta) * X - (gamma0 * L * h) * G
        X = lam * Z + (1.0 - lam) * Ynew
        Y = Ynew
        F = fval(A, b, a, alpha, X)
        F = np.where(np.isfinite(F), F, np.inf)
        fb = np.minimum(fb, F)
        it[active] += 1
        active &= (F - fs[:, None] > eps)
        if record:
            hist.append(F.copy())
    return dict(it=it, fb=fb, hist=np.array(hist) if record else None)


def run_agd_stoch(A, b, a, xs, fs, alpha, X0, batch,
                  seed=SEED, eps=1e-3, max_iter=50000, record=False):
    E, S, n = X0.shape
    M = A.shape[1]
    L, mu = 1.0 + alpha, alpha
    tau = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
    X = X0.copy()
    X_prev = X0.copy()
    sample = make_batch_sampler(M, seed)
    F = fval(A, b, a, alpha, X)
    fb = np.where(np.isfinite(F), F, np.inf)
    active = fb - fs[:, None] > eps
    it = np.zeros((E, S), dtype=int)
    hist = []
    h = 1 / (2 * L)
    for k in range(max_iter):
        if not active.any():
            break
        Y = X + tau * (X - X_prev)
        indices = sample(E, S, batch)
        G = stoch_grad(A, b, a, alpha, Y, indices)
        X_prev[active] = X[active]
        X[active] = Y[active] - h * G[active]
        F = fval(A, b, a, alpha, X)
        F = np.where(np.isfinite(F), F, np.inf)
        fb = np.minimum(fb, F)
        it[active] += 1
        active &= (F - fs[:, None] > eps)
        if record:
            hist.append(F.copy())
    return dict(it=it, fb=fb, hist=np.array(hist) if record else None)


METHODS = {"LC-M": run_lcm_stoch, "AGD": run_agd_stoch}


def batch_size(n, label):
    if label == "1":
        return 1
    if label == "n":
        return n
    return max(1, n // int(label.split("/")[1]))


def batch_grid(n):
    grid = []
    for label in BATCH_LABELS:
        size = batch_size(n, label)
        if all(size != b for _, b in grid):
            grid.append((label, size))
    return grid


def new_output_paths():
    if not Path("main_experiment.json").exists() and not Path("experiment_out").exists():
        return Path("main_experiment.json"), Path("experiment_out")
    k = 2
    while True:
        json_path = Path(f"main_experiment_{k}.json")
        out_dir = Path(f"experiment_out_{k}")
        if not json_path.exists() and not out_dir.exists():
            return json_path, out_dir
        k += 1


def run_task(task):
    method, n, label, out_dir = task
    out_dir = Path(out_dir)
    size = batch_size(n, label)
    m = n // 2
    A, a, b, xs, fs, kappas = make_data(n, m, E_MAIN, ALPHA, seed=SEED + n)
    X0 = make_starts(xs, S_MAIN, RADIUS, np.random.default_rng(SEED + 1000 + n))
    record = True
    started = time.process_time()
    out = METHODS[method](A, b, a, xs, fs, ALPHA, X0, size,
                          seed=SEED, eps=EPS, max_iter=MAX_ITER, record=record)
    elapsed = time.process_time() - started
    it = out["it"]
    gap = out["fb"] - fs[:, None]
    tag = f"{method}_n{n}_{label.replace('/', '-')}"
    out_dir.mkdir(exist_ok=True)
    arrays = dict(it=it, fb=out["fb"], gap=gap, fs=fs)
    if record:
        arrays["hist"] = out["hist"]
    np.savez_compressed(out_dir / f"{tag}.npz", **arrays)
    row = {
        "method": method,
        "n": n,
        "m": m,
        "b": size,
        "batch": label,
        "examples": E_MAIN,
        "starts": S_MAIN,
        "eps": EPS,
        "max_iter": MAX_ITER,
        "it_mean": float(it.mean()),
        "it_median": float(np.median(it)),
        "it_max": int(it.max()),
        "it_std": float(it.std()),
        "share_at_cap": float(np.mean(it >= MAX_ITER)),
        "share_converged": float(np.mean((it < MAX_ITER) & (gap <= EPS))),
        "gap_mean": float(np.mean(gap)),
        "time_ms": elapsed / (E_MAIN * S_MAIN) * 1e3,
        "iter_time_ms": elapsed / max(1.0, float(it.sum())) * 1e3,
        "config_time_s": float(elapsed),
        "shard": f"{tag}.npz",
    }
    return row


def main():
    json_path, out_dir = new_output_paths()
    out_dir.mkdir(exist_ok=True)
    tasks = [(method, n, label, str(out_dir))
             for method in METHODS
             for n in N_VALUES
             for label, size in batch_grid(n)]
    rows = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_task, task): task for task in tasks}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:
                task = futures[fut]
                print(f"[{k:3d}/{len(tasks)}] FAILED {task}: {exc}", flush=True)
                continue
            rows.append(row)
            print(f"[{k:3d}/{len(tasks)}] {row['method']:4s} n={row['n']:3d} "
                  f"b={row['b']:3d} ({row['batch']:5s}) it={row['it_mean']:8.1f} "
                  f"cpu={row['config_time_s']:8.1f} c", flush=True)
    rows.sort(key=lambda row: (row["method"], row["n"], row["b"]))
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    shards = len(list(out_dir.glob("*.npz")))
    print(f"готово за {time.perf_counter() - started:.1f} c; строк {len(rows)}; "
          f"{json_path}; файлов в {out_dir}: {shards}")


if __name__ == "__main__":
    main()
