#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная 2, задание 2: LC-M / AGD с минибатчингом.

Что изменено относительно run_experiment_v1.py
-----------------------------------------------
* ни одного np.einsum: все свёртки через matmul / @;
* MAX_ITER = 2000;
* данные (A, a, b, x*, f*) генерируются ОДИН раз на каждое n и кэшируются
  в experiment_v2/data/*.npz (в старой версии 100 задач cvxpy решались
  заново для каждой конфигурации);
* время меряется несколькими независимыми способами, и в JSON сохраняются
  ВСЕ сырые повторы, чтобы потом выбрать метрику без повторного прогона:
      grad          -- один вызов стохастического градиента (E,S,b)
      fval          -- один вызов полного fval (E,S)
      grad_fval     -- градиент + fval
      step          -- полная итерация алгоритма (grad + fval + update + маска)
      single_task   -- одна задача, один старт (E=1, S=1)  [старая метрика]
      single_exp    -- один эксперимент, все старты (E=1, S=100)
      full_run      -- весь векторизованный прогон (E=100, S=100), wall + cpu
* один процесс на физическое ядро (multiprocessing). Для чистого wall-time
  без конкуренции запускайте с --workers 1.

JSON
----
main_experiment_v2*.json -- плоский список строк, СОВМЕСТИМЫЙ по полям
                            со старым main_experiment.json (method, n, m, b,
                            batch, it_mean, time_ms, iter_time_ms,
                            time_full_ms, ...), плюс новые поля.
experiment_v2*/results.json     -- то же самое (архив рядом с шардами)
experiment_v2*/timing_raw.json  -- сырые повторы всех замеров
experiment_v2*/meta.json        -- параметры запуска
experiment_v2*/it/*.npz         -- it, gap, fb, fs по каждой задаче
experiment_v2*/summary.csv      -- удобная таблица

Примеры запуска
---------------
    cd /Users/kitsumetri/Desktop/Kuzmin-Lab2

    # быстрый прогон на всех физических ядрах (основной результат)
    .venv/bin/python run_experiment.py --workers 8

    # то же, но с чистым wall-time (без конкуренции между процессами)
    .venv/bin/python run_experiment.py --workers 1 --tag clean

    # перегнать заново все 6 серий (n/2 полный и n/2+rep с повторами)
    .venv/bin/python run_experiment.py --workers 8

    # только пересчитать время по уже готовым данным (без прогона)
    #   -> см. experiment_v2*/timing_raw.json, всё уже сохранено
"""

import os

# BLAS/OpenMP должны быть однопоточными ДО импорта numpy.
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import socket
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# параметры задачи
# ---------------------------------------------------------------------------
ALPHA = 0.01                 # фиксированное значение для проверок
ALPHA_LO, ALPHA_HI = 3e-4, 1e-1   # alpha_e ~ LogUniform: kappa(f) ~ 10 ... 3e3
EPS_DEFAULT = 0.01
RADIUS = 10.0
KAPPA_LO, KAPPA_HI = 20.0, 1e4    # kappa(A) ~ 20 ... 10^4 (ниже 20 -- медленная зона для мини-батчей)
SEED = 2281337
E_MAIN = 100
S_MAIN = 100
MAX_ITER_DEFAULT = 2000
N_VALUES_DEFAULT = tuple(range(10, 101, 10))
BATCH_LABELS = ("1", "n/10", "n/5", "n/2", "n/2+rep", "n")
METHODS_DEFAULT = ("LC-M", "AGD")

# индексы «одной задачи» для старой метрики time_ms (1-based: 9 и 74)
TASK_IDX = 8
START_IDX = 73

TIMING_ITERS = 5       # итераций для замера полной итерации
MICRO_REPEATS = 7      # повторов для grad / fval
RUN_REPEATS = 3        # повторов для single_task / single_exp / step

DATA_CACHE = {}


# ---------------------------------------------------------------------------
# утилиты
# ---------------------------------------------------------------------------
def physical_cores() -> int:
    """Число физических ядер (не логических потоков)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"], text=True).strip()
            return max(1, int(out))
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    return max(1, os.cpu_count() or 1)


def m_for(n: int, rule: str) -> int:
    """m -- число строк A и число слагаемых M. НЕ размер батча."""
    if rule == "half":
        return max(1, n // 2)
    if rule == "third":
        return max(1, n // 3)
    if rule == "three_quarters":
        return max(1, 3 * n // 4)
    raise ValueError(f"неизвестное правило m: {rule}")


def experiment_grid(n: int, m: int) -> list:
    """6 серий: b=n/2 без повторов (полный GD) и b=n/2 с повторами."""
    specs = [
        ("1", 1, "auto"),
        ("n/10", max(1, n // 10), "auto"),
        ("n/5", max(1, n // 5), "auto"),
        ("n/2", m, "auto"),        # b == m -> все строки без повторов
        ("n/2+rep", m, "with"),    # те же b, но обычная выборка с повторами
        ("n", n, "auto"),
    ]
    grid = []
    for label, b, mode in specs:
        if all(not (b == bb and mode == mm) for _, bb, mm in grid):
            grid.append((label, b, mode))
    return grid


def physical_batch(b: int, m: int) -> int:
    """Сколько РАЗНЫХ строк реально участвует в батче."""
    return min(b, m)


# ---------------------------------------------------------------------------
# данные
# ---------------------------------------------------------------------------
def make_A(n: int, m: int, kappa_A: float, rng) -> np.ndarray:
    if not np.isfinite(kappa_A) or kappa_A < 1.0:
        raise ValueError(f"kappa_A должно быть >= 1, получено {kappa_A}")
    U, _ = np.linalg.qr(rng.normal(size=(m, m)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.logspace(0.0, -np.log10(kappa_A), m)
    return (U * s) @ V[:m, :]


def solve_socp(Ae, be, ae, alpha):
    import cvxpy as cp

    m, n = Ae.shape
    x = cp.Variable(n)
    r = Ae @ x - be
    obj = (cp.sum(cp.norm(cp.vstack([np.ones(m), r]), 2, axis=0) - 1)
           + alpha / 2 * cp.sum_squares(x - ae))
    prob = cp.Problem(cp.Minimize(obj))
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-10, max_iters=200000)
    if prob.status not in ("optimal", "optimal_inaccurate") or x.value is None:
        raise RuntimeError(f"CVXPY failed: status={prob.status}")
    return np.asarray(x.value).ravel()


def _alpha_vec(alpha, E):
    """alpha: скаляр или массив длины E -> массив (E,)."""
    al = np.asarray(alpha, dtype=float)
    if al.ndim == 0:
        return np.full(E, float(al))
    al = al.reshape(-1)
    if al.size != E:
        raise ValueError(f"alpha: ожидалось {E} значений, получено {al.size}")
    return al


def fval_all(A, b, a, alpha, X):
    """f для всех (E,S). Внутри (E,m,S), без einsum."""
    R = np.matmul(A, X.transpose(0, 2, 1)) - b[:, :, None]
    al = _alpha_vec(alpha, X.shape[0])
    return (np.sum(np.sqrt(1.0 + R * R) - 1.0, axis=1)
            + 0.5 * al[:, None] * np.sum((X - a[:, None, :]) ** 2, axis=2))


def grad_all(A, b, a, alpha, X):
    """Полный градиент для всех (E,S)."""
    R = np.matmul(A, X.transpose(0, 2, 1)) - b[:, :, None]
    W = R / np.sqrt(1.0 + R * R)
    G = np.matmul(A.transpose(0, 2, 1), W)          # (E,n,S)
    al = _alpha_vec(alpha, X.shape[0])
    return G.transpose(0, 2, 1) + al[:, None, None] * (X - a[:, None, :])


def make_data(n, m, E, seed=0, alpha=None,
              alpha_lo=ALPHA_LO, alpha_hi=ALPHA_HI,
              kappa_lo=KAPPA_LO, kappa_hi=KAPPA_HI):
    """E примеров.

    alpha=None  -- alpha_e ~ LogUniform[alpha_lo, alpha_hi] (разные задачи);
    alpha=число -- одно и то же alpha для всех примеров;
    alpha=массив -- явные значения длины E.
    kappa(A) у каждого примера своя: LogUniform[kappa_lo, kappa_hi].
    """
    rng = np.random.default_rng(seed)
    kappas = np.exp(rng.uniform(np.log(kappa_lo), np.log(kappa_hi), size=E))
    if alpha is None:
        alphas = np.exp(rng.uniform(np.log(alpha_lo), np.log(alpha_hi), size=E))
    else:
        alphas = _alpha_vec(alpha, E).copy()

    A = np.empty((E, m, n))
    for e in range(E):
        A[e] = make_A(n, m, kappas[e], rng)

    x_true = rng.normal(size=(E, n))
    a = x_true + 0.5 * rng.normal(size=(E, n))
    b = np.matmul(A, x_true[..., None])[..., 0]
    xs = np.empty_like(a)     # x*
    fs = np.empty(E)          # f(x*)
    for e in range(E):
        xs[e] = solve_socp(A[e], b[e], a[e], alphas[e])
        fs[e] = fval_all(A[e:e + 1], b[e:e + 1], a[e:e + 1], alphas[e],
                         xs[e][None, None, :])[0, 0]
    return A, a, b, xs, fs, alphas, kappas


def make_starts(xs, S, radius, rng):
    d = rng.normal(size=(xs.shape[0], S, xs.shape[1]))
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    return xs[:, None, :] + radius * d


# ---------------------------------------------------------------------------
# сэмплирование батча
# ---------------------------------------------------------------------------
def make_batch_sampler(M, seed=SEED, mode="auto"):
    """mode:
       'auto' -- b == M: все M строк без повторов (точный полный градиент);
                 иначе -- с повторами, как в задании;
       'with' -- всегда с повторами (как в старом отчёте).
    """
    rng = np.random.default_rng(seed)
    all_rows = np.arange(M, dtype=np.int64)

    def sample(E, S, b):
        if mode == "auto" and b == M:
            return np.broadcast_to(all_rows, (E, S, M))
        return rng.integers(0, M, size=(E, S, b), dtype=np.int64)

    return sample


# ---------------------------------------------------------------------------
# одна итерация: градиент и fval (без einsum)
# ---------------------------------------------------------------------------
def _active_grad(A, b, a, alpha, X, indices, active, m):
    E, S, n = X.shape
    batch = indices.shape[-1]
    al = _alpha_vec(alpha, E)
    G = np.zeros((E, S, n))
    for e in range(E):
        s_act = np.flatnonzero(active[e])
        if s_act.size == 0:
            continue
        Xe = X[e, s_act]
        ie = indices[e, s_act]
        Ab = A[e, ie]                               # (s,b,n)
        r = np.matmul(Ab, Xe[..., None])[..., 0] - b[e, ie]
        w = r / np.sqrt(1.0 + r * r)
        G[e, s_act] = (m / batch) * np.matmul(
            Ab.transpose(0, 2, 1), w[..., None])[..., 0]
        G[e, s_act] += al[e] * (Xe - a[e])
    return G


def _active_fval(A, b, a, alpha, X, active):
    E, S, n = X.shape
    al = _alpha_vec(alpha, E)
    F = np.full((E, S), np.inf)
    for e in range(E):
        s_act = np.flatnonzero(active[e])
        if s_act.size == 0:
            continue
        Xe = X[e, s_act]
        R = Xe @ A[e].T - b[e]                      # (s,m)
        F[e, s_act] = (np.sum(np.sqrt(1.0 + R * R) - 1.0, axis=1)
                       + 0.5 * al[e] * np.sum((Xe - a[e]) ** 2, axis=1))
    return F


def lcm_params(L, mu):
    lam = np.sqrt(mu / L)
    eta = 1.0 / L
    gamma = 1.0 / (mu + lam * L)
    beta = lam * L * gamma
    return lam, eta, gamma, beta


# ---------------------------------------------------------------------------
# алгоритмы
# ---------------------------------------------------------------------------
def run_lcm_stoch(A, b, a, xs, fs, alpha, X0, batch, seed=SEED, eps=EPS_DEFAULT,
                  max_iter=MAX_ITER_DEFAULT, record=False, *, batch_sampler=None):
    E, S, n = X0.shape
    M = A.shape[1]
    al = _alpha_vec(alpha, E)
    L, mu = 1.0 + al, al
    lam, eta0, gamma0, beta = lcm_params(L, mu)
    X, Z = X0.copy(), X0.copy()
    sample = make_batch_sampler(M, seed) if batch_sampler is None else batch_sampler
    active = np.ones((E, S), bool)
    it = np.zeros((E, S), int)
    fb = np.full((E, S), np.inf)
    F_last = np.full((E, S), np.inf)
    hist = []
    h = 1.0 / (2.0 * L)
    # параметры, свои для каждого примера, разложенные по (E,S)
    h_es = np.broadcast_to(h[:, None], (E, S))
    lam_es = np.broadcast_to(lam[:, None], (E, S))
    beta_es = np.broadcast_to(beta[:, None], (E, S))
    glh_es = np.broadcast_to((gamma0 * L * h)[:, None], (E, S))
    k = -1

    for k in range(max_iter):
        if not active.any():
            break
        indices = sample(E, S, batch)
        G = _active_grad(A, b, a, al, X, indices, active, M)

        Xa = X[active]
        Za = Z[active]
        Ga = G[active]
        h_a = h_es[active][:, None]
        lam_a = lam_es[active][:, None]
        beta_a = beta_es[active][:, None]
        glh_a = glh_es[active][:, None]
        Ynew = Xa - h_a * Ga
        Zn = beta_a * Za + (1.0 - beta_a) * Xa - glh_a * Ga
        X[active] = lam_a * Zn + (1.0 - lam_a) * Ynew
        Z[active] = Zn

        F = _active_fval(A, b, a, al, X, active)
        F_last = np.where(active, F, F_last)
        fb = np.minimum(fb, F)
        it[active] += 1
        active &= (F - fs[:, None] > eps)

        if record:
            hist.append(F_last.copy())

    return dict(it=it, fb=fb, iters_run=k + 1,
                hist=np.array(hist) if record else None)


def run_agd_stoch(A, b, a, xs, fs, alpha, X0, batch, seed=SEED,
                  eps=EPS_DEFAULT, max_iter=MAX_ITER_DEFAULT,
                  record=False, *, batch_sampler=None):
    E, S, n = X0.shape
    M = A.shape[1]
    al = _alpha_vec(alpha, E)
    L, mu = 1.0 + al, al
    tau = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))

    X = X0.copy()
    X_prev = X0.copy()
    sample = make_batch_sampler(M, seed) if batch_sampler is None else batch_sampler

    F = fval_all(A, b, a, al, X)
    F = np.where(np.isfinite(F), F, np.inf)
    F_last = F.copy()
    fb = F.copy()
    active = fb - fs[:, None] > eps
    it = np.zeros((E, S), dtype=int)
    hist = []
    h = 1.0 / (2.0 * L)
    tau_es = np.broadcast_to(tau[:, None], (E, S))
    h_es = np.broadcast_to(h[:, None], (E, S))
    Y = np.empty_like(X)
    k = -1

    for k in range(max_iter):
        if not active.any():
            break

        Xa = X[active]
        Y[active] = Xa + tau_es[active][:, None] * (Xa - X_prev[active])
        indices = sample(E, S, batch)
        G = _active_grad(A, b, a, al, Y, indices, active, M)

        X_prev[active] = Xa
        X[active] = Y[active] - h_es[active][:, None] * G[active]

        F = _active_fval(A, b, a, al, X, active)
        F_last = np.where(active, F, F_last)
        fb = np.minimum(fb, F)
        it[active] += 1
        active &= (F - fs[:, None] > eps)

        if record:
            hist.append(F_last.copy())

    return dict(it=it, fb=fb, iters_run=k + 1,
                hist=np.array(hist) if record else None)


METHODS = {"LC-M": run_lcm_stoch, "AGD": run_agd_stoch}


# ---------------------------------------------------------------------------
# замеры времени
# ---------------------------------------------------------------------------
def _bench(fn, repeats):
    """Возвращает (wall_s, cpu_s) по повторам. Один прогрев + repeats."""
    fn()
    wall, cpu = [], []
    gc_was = __import__("gc").isenabled()
    __import__("gc").disable()
    try:
        for _ in range(repeats):
            w0 = time.perf_counter()
            c0 = time.process_time()
            fn()
            cpu.append(time.process_time() - c0)
            wall.append(time.perf_counter() - w0)
    finally:
        if gc_was:
            __import__("gc").enable()
    return wall, cpu


def _med(a):
    a = [float(x) for x in a]
    return float(np.median(a)) if a else float("nan")


def _mean(a):
    a = [float(x) for x in a]
    return float(np.mean(a)) if a else float("nan")


# ---------------------------------------------------------------------------
# одна конфигурация
# ---------------------------------------------------------------------------
def load_data(n, m, data_dir):
    key = (n, m)
    if key in DATA_CACHE:
        return DATA_CACHE[key]
    z = np.load(Path(data_dir) / f"n{n}_m{m}.npz")
    out = (z["A"], z["a"], z["b"], z["xs"], z["fs"],
           z["alphas"], z["kappas"])
    DATA_CACHE[key] = out
    return out


def run_config(task):
    (method, n, m, label, b, data_dir,
     out_dir, eps, max_iter, sampling_mode, do_timing,
     task_idx, start_idx) = task

    A, a, bvec, xs, fs, alphas, kappas = load_data(n, m, data_dir)
    X0 = make_starts(xs, S_MAIN, RADIUS, np.random.default_rng(SEED + 1000 + n))

    run = METHODS[method]

    # --- основной векторизованный прогон (E,S) -----------------------------
    w0 = time.perf_counter()
    c0 = time.process_time()
    out = run(A, bvec, a, xs, fs, alphas, X0, b,
              seed=SEED, eps=eps, max_iter=max_iter,
              batch_sampler=make_batch_sampler(m, SEED, sampling_mode))
    cpu_full = time.process_time() - c0
    wall_full = time.perf_counter() - w0

    it = out["it"]
    gap = out["fb"] - fs[:, None]
    tag = f"{method}_n{n}_{label.replace('/', '-').replace('+', 'plus')}"
    shard = Path(out_dir) / "it" / f"{tag}.npz"
    np.savez_compressed(shard, it=it, gap=gap, fb=out["fb"], fs=fs,
                        iters_run=out["iters_run"])

    # --- старая метрика: одна задача, один старт (E=1,S=1) -----------------
    sl_e = slice(task_idx, task_idx + 1)
    X0_single = X0[sl_e, start_idx:start_idx + 1]

    al_single = alphas[sl_e]

    def one_task():
        # свежий сэмплер на каждый запуск: повторы идентичны
        return run(A[sl_e], bvec[sl_e], a[sl_e], xs[sl_e], fs[sl_e], al_single,
                   X0_single, b, seed=SEED, eps=eps, max_iter=max_iter,
                   batch_sampler=make_batch_sampler(m, SEED, sampling_mode))

    single_runs, single_cpus = [], []
    single_it = 0
    if do_timing:
        for _ in range(RUN_REPEATS):
            t0 = time.perf_counter()
            c0 = time.process_time()
            o = one_task()
            single_cpus.append(time.process_time() - c0)
            single_runs.append(time.perf_counter() - t0)
            single_it = int(o["it"][0, 0])

    # --- один эксперимент, все старты (E=1,S=100) --------------------------
    X0_exp = X0[sl_e, :]

    def one_experiment():
        return run(A[sl_e], bvec[sl_e], a[sl_e], xs[sl_e], fs[sl_e], al_single,
                   X0_exp, b, seed=SEED, eps=eps, max_iter=max_iter,
                   batch_sampler=make_batch_sampler(m, SEED, sampling_mode))

    exp_runs, exp_cpus = [], []
    exp_it_mean = float("nan")
    if do_timing:
        for _ in range(RUN_REPEATS):
            t0 = time.perf_counter()
            c0 = time.process_time()
            o = one_experiment()
            exp_cpus.append(time.process_time() - c0)
            exp_runs.append(time.perf_counter() - t0)
            exp_it_mean = float(o["it"].mean())

    # --- микро-замеры компонент итерации -----------------------------------
    timing = {
        "full_run": {"wall_s": [wall_full], "cpu_s": [cpu_full]},
        "single_task": {"wall_s": single_runs, "cpu_s": single_cpus},
        "single_exp": {"wall_s": exp_runs, "cpu_s": exp_cpus},
        "grad": {"wall_s": [], "cpu_s": []},
        "fval": {"wall_s": [], "cpu_s": []},
        "grad_fval": {"wall_s": [], "cpu_s": []},
        "step": {"wall_s": [], "cpu_s": []},
    }

    if do_timing:
        sample_micro = make_batch_sampler(m, SEED, sampling_mode)
        idx = sample_micro(E_MAIN, S_MAIN, b)
        active_all = np.ones((E_MAIN, S_MAIN), bool)

        def f_grad():
            return _active_grad(A, bvec, a, alphas, X0, idx, active_all, m)

        def f_fval():
            return _active_fval(A, bvec, a, alphas, X0, active_all)

        def f_grad_fval():
            return f_grad(), f_fval()

        g_w, g_c = _bench(f_grad, MICRO_REPEATS)
        v_w, v_c = _bench(f_fval, MICRO_REPEATS)
        b_w, b_c = _bench(f_grad_fval, MICRO_REPEATS)
        timing["grad"] = {"wall_s": g_w, "cpu_s": g_c}
        timing["fval"] = {"wall_s": v_w, "cpu_s": v_c}
        timing["grad_fval"] = {"wall_s": b_w, "cpu_s": b_c}

        # полная итерация: 5 итераций алгоритма, eps = -1 => не останавливается
        def f_step():
            return run(A, bvec, a, xs, fs, alphas, X0, b, seed=SEED,
                       eps=-1.0, max_iter=TIMING_ITERS,
                       batch_sampler=make_batch_sampler(m, SEED, sampling_mode))

        s_w, s_c = _bench(f_step, RUN_REPEATS)
        timing["step"] = {"wall_s": [x / TIMING_ITERS for x in s_w],
                          "cpu_s": [x / TIMING_ITERS for x in s_c]}

    # --- агрегаты ----------------------------------------------------------
    it_mean = float(it.mean())
    it_max = int(it.max())
    share_cap = float(np.mean(it >= max_iter))
    share_conv = float(np.mean((it < max_iter) & (gap <= eps)))
    den = E_MAIN * S_MAIN          # число задач в одном векторизованном вызове
    grad_ms = _med(timing["grad"]["wall_s"]) * 1e3
    fval_ms = _med(timing["fval"]["wall_s"]) * 1e3
    grad_fval_ms = _med(timing["grad_fval"]["wall_s"]) * 1e3
    step_ms = _med(timing["step"]["wall_s"]) * 1e3
    grad_cpu_ms = _med(timing["grad"]["cpu_s"]) * 1e3
    fval_cpu_ms = _med(timing["fval"]["cpu_s"]) * 1e3
    grad_fval_cpu_ms = _med(timing["grad_fval"]["cpu_s"]) * 1e3
    step_cpu_ms = _med(timing["step"]["cpu_s"]) * 1e3
    single_med = _med(single_runs)
    exp_med = _med(exp_runs)
    config_time = float(cpu_full)
    time_ms = single_med * 1e3
    iter_time_ms = time_ms / max(1, single_it)

    row = {
        # ---- поля старого JSON (в тех же единицах) ----
        "method": method,
        "n": int(n),
        "m": int(m),
        "b": int(b),
        "batch": label,
        "examples": int(E_MAIN),
        "starts": int(S_MAIN),
        "eps": float(eps),
        "max_iter": int(max_iter),
        "alpha_median": float(np.median(alphas)),
        "alpha_min": float(np.min(alphas)),
        "alpha_max": float(np.max(alphas)),
        "kappa_A_median": float(np.median(kappas)),
        "kappa_A_min": float(np.min(kappas)),
        "kappa_A_max": float(np.max(kappas)),
        "it_mean": it_mean,
        "it_median": float(np.median(it)),
        "it_max": it_max,
        "it_std": float(it.std()),
        "share_at_cap": share_cap,
        "share_converged": share_conv,
        "gap_mean": float(np.mean(gap)),
        "time_run_1_s": float(single_runs[0]) if len(single_runs) > 0 else float("nan"),
        "time_run_2_s": float(single_runs[1]) if len(single_runs) > 1 else float("nan"),
        "time_run_3_s": float(single_runs[2]) if len(single_runs) > 2 else float("nan"),
        "time_run_mean_s": _mean(single_runs),
        "time_run_median_s": single_med,
        "single_it": int(single_it),
        "single_task": int(task_idx + 1),
        "single_start": int(start_idx + 1),
        "time_ms": time_ms,
        "iter_time_ms": iter_time_ms,
        "time_full_ms": config_time / (E_MAIN * S_MAIN) * 1e3,
        "config_time_s": config_time,
        "shard": str(Path("it") / f"{tag}.npz"),

        # ---- новые поля ----
        "pid": os.getpid(),
        "sampling": sampling_mode,
        "b_over_m": float(b / m),
        "b_over_n": float(b / n),
        "b_effective": int(physical_batch(b, m)),
        "is_full_batch": bool(b == m and sampling_mode != "with"),
        "is_full_size": bool(b == m),
        "is_oversampled": bool(b > m),
        "n_loop_iter": int(out["iters_run"]),
        "point_iters": int(it.sum()),
        "config_wall_s": float(wall_full),
        "config_cpu_s": float(cpu_full),
        "time_full_wall_ms": float(wall_full / (E_MAIN * S_MAIN) * 1e3),
        "wall_per_loop_iter_ms": float(wall_full / max(1, out["iters_run"]) * 1e3),
        "cpu_per_loop_iter_ms": float(cpu_full / max(1, out["iters_run"]) * 1e3),

        # время ОДНОЙ итерации для ВСЕХ E*S задач (как мерили)
        "time_grad_iter_all_ms": grad_ms,
        "time_fval_iter_all_ms": fval_ms,
        "time_grad_fval_iter_all_ms": grad_fval_ms,
        "time_step_iter_all_ms": step_ms,
        # то же в пересчёте на ОДНУ задачу
        "time_grad_iter_per_point_ms": grad_ms / den,
        "time_fval_iter_per_point_ms": fval_ms / den,
        "time_grad_fval_iter_per_point_ms": grad_fval_ms / den,
        "time_step_iter_per_point_ms": step_ms / den,
        # то же по CPU-времени (устойчиво при параллельных workers)
        "time_grad_iter_all_cpu_ms": grad_cpu_ms,
        "time_fval_iter_all_cpu_ms": fval_cpu_ms,
        "time_grad_fval_iter_all_cpu_ms": grad_fval_cpu_ms,
        "time_step_iter_all_cpu_ms": step_cpu_ms,
        "time_grad_iter_per_point_cpu_ms": grad_cpu_ms / den,
        "time_fval_iter_per_point_cpu_ms": fval_cpu_ms / den,
        "time_grad_fval_iter_per_point_cpu_ms": grad_fval_cpu_ms / den,
        "time_step_iter_per_point_cpu_ms": step_cpu_ms / den,
        "time_single_task_med_ms": single_med * 1e3,
        "time_single_task_mean_ms": _mean(single_runs) * 1e3,
        "time_single_task_cpu_med_ms": _med(single_cpus) * 1e3,
        "time_single_exp_med_ms": exp_med * 1e3,
        "time_single_exp_mean_ms": _mean(exp_runs) * 1e3,
        "time_single_exp_cpu_med_ms": _med(exp_cpus) * 1e3,
        "single_exp_it_mean": exp_it_mean,
        "single_exp_per_task_ms": exp_med * 1e3 / S_MAIN,

        # ---- готовые кандидаты метрики T (мс на задачу) ----
        "T_single_task_ms": single_med * 1e3,
        "T_full_cpu_per_task_ms": config_time / (E_MAIN * S_MAIN) * 1e3,
        "T_full_wall_per_task_ms": float(wall_full / (E_MAIN * S_MAIN) * 1e3),
        "T_single_exp_per_task_ms": exp_med * 1e3 / S_MAIN,
        "T_mean_grad_fval_ms": it_mean * grad_fval_ms / den,
        "T_mean_grad_only_ms": it_mean * grad_ms / den,
        "T_mean_step_ms": it_mean * step_ms / den,
        "T_single_task_cpu_ms": _med(single_cpus) * 1e3,
        "T_mean_grad_fval_cpu_ms": it_mean * grad_fval_cpu_ms / den,
        "T_mean_step_cpu_ms": it_mean * step_cpu_ms / den,
    }

    return row, tag, timing


# ---------------------------------------------------------------------------
# данные на диск
# ---------------------------------------------------------------------------
def prepare_data(ns, m_rule, data_dir, rebuild=False):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for n in ns:
        m = m_for(n, m_rule)
        path = data_dir / f"n{n}_m{m}.npz"
        if path.exists() and not rebuild:
            with np.load(path) as z:
                fresh = (
                    "alphas" in z.files and "kappas" in z.files
                    and "kappa_lo" in z.files
                    and float(z["kappa_lo"]) == KAPPA_LO
                    and float(z["alpha_lo"]) == ALPHA_LO
                )
            if fresh:
                print(f"данные: n={n:3d} m={m:3d}  (кэш {path})", flush=True)
                continue
            print(f"данные: n={n:3d} m={m:3d}  кэш устарел, пересоздаю",
                  flush=True)
        t0 = time.perf_counter()
        A, a, b, xs, fs, alphas, kappas = make_data(
            n, m, E_MAIN, SEED + n)
        np.savez_compressed(path, A=A, a=a, b=b, xs=xs, fs=fs,
                            alphas=alphas, kappas=kappas,
                            alpha_lo=ALPHA_LO, alpha_hi=ALPHA_HI,
                            kappa_lo=KAPPA_LO, kappa_hi=KAPPA_HI)
        print(f"данные: n={n:3d} m={m:3d}  сгенерированы за "
              f"{time.perf_counter() - t0:.1f} c", flush=True)


# ---------------------------------------------------------------------------
# проверка корректности matmul-версии
# ---------------------------------------------------------------------------
def self_check():
    rng = np.random.default_rng(123)
    E, S, n, m = 2, 1, 12, 6
    A = rng.normal(size=(E, m, n))
    a = rng.normal(size=(E, n))
    b = rng.normal(size=(E, m))
    X = rng.normal(size=(E, S, n))

    G = grad_all(A, b, a, ALPHA, X)
    h = 1e-6
    fd_err = 0.0
    for j in range(n):
        d = np.zeros_like(X)
        d[..., j] = h
        fd = (fval_all(A, b, a, ALPHA, X + d)
              - fval_all(A, b, a, ALPHA, X - d)) / (2 * h)
        fd_err = max(fd_err, float(np.max(np.abs(fd - G[..., j]))))

    idx = np.broadcast_to(np.arange(m), (E, S, m))
    act = np.ones((E, S), bool)
    G_batch = _active_grad(A, b, a, ALPHA, X, idx, act, m)
    F_batch = _active_fval(A, b, a, ALPHA, X, act)
    g_err = float(np.max(np.abs(G_batch - G)))
    f_err = float(np.max(np.abs(F_batch - fval_all(A, b, a, ALPHA, X))))

    print(f"self-check: grad vs FD = {fd_err:.2e} | "
          f"batch=m vs full grad = {g_err:.2e} | "
          f"batch fval vs full = {f_err:.2e}", flush=True)
    assert fd_err < 1e-5 and g_err < 1e-10 and f_err < 1e-10


# ---------------------------------------------------------------------------
# выводы
# ---------------------------------------------------------------------------
def write_csv(rows, path):
    cols = [
        "method", "n", "m", "b", "batch", "sampling", "b_over_m",
        "is_full_batch", "is_full_size", "is_oversampled",
        "alpha_median", "alpha_min", "alpha_max",
        "kappa_A_median", "kappa_A_min", "kappa_A_max",
        "it_mean", "it_median", "it_max", "share_at_cap", "share_converged",
        "gap_mean", "n_loop_iter", "point_iters",
        "time_ms", "iter_time_ms", "time_full_ms", "time_full_wall_ms",
        "time_grad_iter_all_ms", "time_fval_iter_all_ms",
        "time_grad_fval_iter_all_ms", "time_step_iter_all_ms",
        "time_grad_iter_per_point_ms", "time_fval_iter_per_point_ms",
        "time_grad_fval_iter_per_point_ms", "time_step_iter_per_point_ms",
        "time_grad_iter_all_cpu_ms", "time_fval_iter_all_cpu_ms",
        "time_grad_fval_iter_all_cpu_ms", "time_step_iter_all_cpu_ms",
        "time_grad_iter_per_point_cpu_ms", "time_fval_iter_per_point_cpu_ms",
        "time_grad_fval_iter_per_point_cpu_ms", "time_step_iter_per_point_cpu_ms",
        "time_single_task_med_ms", "time_single_exp_med_ms",
        "single_exp_per_task_ms",
        "T_single_task_ms", "T_single_task_cpu_ms",
        "T_full_cpu_per_task_ms", "T_full_wall_per_task_ms",
        "T_single_exp_per_task_ms", "T_mean_grad_fval_ms",
        "T_mean_grad_only_ms", "T_mean_step_ms",
        "T_mean_grad_fval_cpu_ms", "T_mean_step_cpu_ms",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


METRICS = (
    "time_ms",
    "time_full_ms",
    "time_full_wall_ms",
    "T_single_task_ms",
    "T_single_exp_per_task_ms",
    "T_full_cpu_per_task_ms",
    "T_mean_grad_only_ms",
    "T_mean_grad_fval_ms",
    "T_mean_step_ms",
    "T_single_task_cpu_ms",
    "T_mean_grad_fval_cpu_ms",
    "T_mean_step_cpu_ms",
)


def print_best(rows):
    print("\n" + "=" * 78)
    print("Лучший батч по каждой метрике (среднее по n; в скобках — есть ли cap)")
    print("=" * 78)
    for method in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == method]
        print(f"\n{method}")
        for metric in METRICS:
            vals = {}
            for label in sorted({r["batch"] for r in sub}):
                ss = [r[metric] for r in sub if r["batch"] == label]
                vals[label] = float(np.mean(ss))
            finite = {k: v for k, v in vals.items() if np.isfinite(v)}
            if not finite:
                print(f"  {metric:28s} -> n/a (нет замеров)")
                continue
            best = min(finite, key=finite.get)
            capped = any(r["share_at_cap"] > 0
                         for r in sub if r["batch"] == best)
            txt = "  ".join(
                (f"{k}={v:.2f}" if np.isfinite(v) else f"{k}=n/a")
                for k, v in vals.items())
            print(f"  {metric:28s} -> {best:5s}  " + txt
                  + ("   [есть несошедшиеся]" if capped else ""))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Lab 2 / Task 2: minibatch LC-M and AGD, matmul, cap 2000.")
    p.add_argument("--workers", type=int, default=physical_cores(),
                   help="число процессов (по умолчанию — физические ядра)")
    p.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT)
    p.add_argument("--eps", type=float, default=EPS_DEFAULT)
    p.add_argument("--m-rule", choices=("half", "third", "three_quarters"),
                   default="half", help="m = n//2 (по умолчанию)")
    p.add_argument("--n", default="10,20,30,40,50,60,70,80,90,100")
    p.add_argument("--methods", default="LC-M,AGD")
    p.add_argument("--out", default="experiment_v2")
    p.add_argument("--json", default="main_experiment_v2.json")
    p.add_argument("--data-dir", default="experiment_data",
                   help="общий кэш данных между запусками")
    p.add_argument("--tag", default="")
    p.add_argument("--rebuild-data", action="store_true")
    p.add_argument("--no-timing", action="store_true",
                   help="только алгоритм, без микро-замеров")
    p.add_argument("--no-self-check", action="store_true")
    return p.parse_args(argv)


def unique_path(path):
    path = Path(path)
    if not path.exists():
        return path
    k = 2
    while True:
        cand = path.with_name(f"{path.stem}_{k}{path.suffix}")
        if not cand.exists():
            return cand
        k += 1


def main(argv=None):
    args = parse_args(argv)
    ns = [int(x) for x in args.n.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    for x in methods:
        if x not in METHODS:
            raise SystemExit(f"неизвестный метод: {x}")

    out_base = args.out + (f"_{args.tag}" if args.tag else "")
    json_base = args.json
    if args.tag:
        jp = Path(args.json)
        json_base = str(jp.with_name(f"{jp.stem}_{args.tag}{jp.suffix}"))
    out_dir = unique_path(out_base)
    json_path = unique_path(json_base)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "it").mkdir()
    data_dir = Path(args.data_dir)

    t_start = time.perf_counter()
    print(f"выход: {out_dir}")
    print(f"json:  {json_path}")
    print(f"физических ядер: {physical_cores()}, процессов: {args.workers}")

    if not args.no_self_check:
        self_check()

    prepare_data(ns, args.m_rule, data_dir, args.rebuild_data)

    tasks = []
    for method in methods:
        for n in ns:
            m = m_for(n, args.m_rule)
            for label, b, mode in experiment_grid(n, m):
                tasks.append((
                    method, n, m, label, b, str(data_dir), str(out_dir),
                    args.eps, args.max_iter, mode,
                    not args.no_timing, TASK_IDX, START_IDX,
                ))

    rows, raw = [], {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(run_config, t): t for t in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                row, tag, timing = fut.result()
            except Exception as exc:
                task = futs[fut]
                print(f"[{k:3d}/{len(tasks)}] FAILED {task[:5]}: {exc}",
                      flush=True)
                continue
            rows.append(row)
            raw[tag] = timing
            print(f"[{k:3d}/{len(tasks)}] {row['method']:4s} n={row['n']:3d} "
                  f"b={row['b']:3d} ({row['batch']:5s}) it={row['it_mean']:8.1f} "
                  f"cap={row['share_at_cap']:.2f} "
                  f"wall={row['config_wall_s']:7.2f}c", flush=True)

    rows.sort(key=lambda r: (r["method"], r["n"], r["b"]))

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "argv": sys.argv,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "physical_cores": physical_cores(),
        "logical_cores": os.cpu_count(),
        "workers": args.workers,
        "examples": E_MAIN,
        "starts": S_MAIN,
        "alpha_loguniform": [ALPHA_LO, ALPHA_HI],
        "kappa_A_loguniform": [KAPPA_LO, KAPPA_HI],
        "conditioning_note": "alpha_e ~ LogUniform[3e-4, 1e-1] => "
                             "kappa(f) = (1+alpha_e)/alpha_e ~ 1e1...3e3; "
                             "kappa(A) ~ LogUniform[20, 1e4]",
        "eps": args.eps,
        "max_iter": args.max_iter,
        "m_rule": args.m_rule,
        "sampling": "per-batch: n/2=auto(full), n/2+rep=with",
        "tag": args.tag,
        "data_dir": str(data_dir),
        "batch_labels": list(BATCH_LABELS),
        "n_values": ns,
        "methods": methods,
        "timing_iters": TIMING_ITERS,
        "micro_repeats": MICRO_REPEATS,
        "run_repeats": RUN_REPEATS,
        "single_task": TASK_IDX + 1,
        "single_start": START_IDX + 1,
        "cpu_affinity": "не пиннится (macOS); один процесс на физическое ядро",
        "note": "time_full_ms/cpu = process_time/(E*S); "
                "T_mean_* = it_mean * per-iteration ms (на задачу); "
                "все сырые повторы — в timing_raw.json",
    }

    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "timing_raw.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(rows, out_dir / "summary.csv")

    print_best(rows)
    print(f"\nготово за {time.perf_counter() - t_start:.1f} c")
    print(f"строк: {len(rows)}; json: {json_path}; архив: {out_dir}")
    print(f"сырые замеры: {out_dir / 'timing_raw.json'}")


if __name__ == "__main__":
    main()
