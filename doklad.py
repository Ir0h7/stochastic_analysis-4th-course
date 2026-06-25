"""
SOVM (Stochastic Optimal Velocity Model)

Реализация стохастической микромодели:
  dv_n = beta*(Vop(s_n) - v_n) dt + sigma0*sqrt(v_n) dW_n   (extended CIR noise)
  dx_n = v_n dt

Численная схема: explicit Euler–Maruyama:
  v^{k+1} = v^k + beta*(Vop(s^k)-v^k)*dt + sigma0*sqrt(max(v^k,0))*sqrt(dt)*N(0,1)
  x^{k+1} = x^k + v^{k+1}*dt

Стабильность: используем пороговые условия из статьи (почти-верная и среднеквадратичная).

Эксперимент: N машин на кольце (ring road), сравнение OVM (sigma0=0) и SOVM (sigma0>0).
"""

from __future__ import annotations
from dataclasses import dataclass
import os
import math
import numpy as np
import matplotlib.pyplot as plt


# 1) Параметры модели
@dataclass
class SOVMParams:
    # OVM parameters
    v0: float = 25.0      # desired/free speed (m/s)
    sc: float = 20.0      # critical headway (m)
    alpha: float = 2.0    # dimensionless constant
    beta: float = 0.5     # reaction coefficient (1/s)
    # stochasticity
    sigma0: float = 1.0   # dissipation coefficient (sqrt(m)/s)
    # geometry
    veh_length: float = 5.0  # vehicle length (m)


# 2) Optimal velocity Vop(s) и производная
def v_op(s: np.ndarray, p: SOVMParams) -> np.ndarray:
    # Vop(s) = v0/2 * (tanh(s/sc - alpha) + tanh(alpha))
    return 0.5 * p.v0 * (np.tanh(s / p.sc - p.alpha) + np.tanh(p.alpha))

def v_op_plus(s: np.ndarray, p: SOVMParams) -> np.ndarray:
    # как в статье: Vop^+ = max(0, Vop), чтобы толкать скорость к неотрицательным значениям
    return np.maximum(0.0, v_op(s, p))

def v_op_prime(s: float, p: SOVMParams) -> float:
    # d/ds Vop(s) = v0/2 * (1/sc) * sech^2(s/sc - alpha)
    z = s / p.sc - p.alpha
    sech2 = 1.0 / (math.cosh(z) ** 2)
    return 0.5 * p.v0 * (1.0 / p.sc) * sech2


# 3) Симуляция на кольце (ring road)
def simulate_sovm_ring(
    N: int,
    se: float,
    T: float,
    dt: float,
    p: SOVMParams,
    stochastic: bool,
    seed: int = 0,
    perturb: bool = True,
):
    """
    N      - число авто
    se     - равновесный интервал (space headway) в метрах
    T, dt  - горизонт и шаг по времени
    stochastic:
        False -> детерминированный OVM
        True  -> SOVM (stochastic OVM)

    Возвращает:
      t:        [steps]
      x_hist:   [steps, N] (unwrapped positions)
      v_hist:   [steps, N]
      s_hist:   [steps, N] gaps
      L:        длина кольца
      ve:       равновесная скорость Vop(se)
    """
    rng = np.random.default_rng(seed)
    steps = int(T / dt) + 1
    sqrt_dt = math.sqrt(dt)

    # длина кольца: N*(длина авто + равновесный зазор)
    L = N * (p.veh_length + se)

    # начальные положения (по порядку вдоль движения), unwrapped
    x = np.arange(N) * (p.veh_length + se)

    # равновесная скорость
    ve = float(v_op_plus(np.array([se]), p)[0])
    v = np.full(N, ve, dtype=float)

    # малое возмущение для запуска динамики (как "пинок")
    if perturb:
        v[0] = max(0.0, ve - 1.0)

    x_hist = np.zeros((steps, N), dtype=float)
    v_hist = np.zeros((steps, N), dtype=float)
    s_hist = np.zeros((steps, N), dtype=float)

    for k in range(steps):
        x_hist[k] = x
        v_hist[k] = v

        # лидер: (n+1) по кольцу
        x_lead = np.roll(x, -1)
        x_lead_adj = x_lead.copy()
        x_lead_adj[-1] += L  # последний "видит" первого через +L

        s = x_lead_adj - x - p.veh_length
        s = np.maximum(s, 1e-3)  # чтобы не уйти в отрицательные/нулевые разрывы
        s_hist[k] = s

        drift = p.beta * (v_op_plus(s, p) - v)

        if stochastic and p.sigma0 > 0:
            xi = rng.normal(0.0, 1.0, size=N)
            diffusion = p.sigma0 * np.sqrt(np.maximum(v, 0.0)) * sqrt_dt * xi
            dv = drift * dt + diffusion
        else:
            dv = drift * dt

        v = np.maximum(0.0, v + dv)
        x = x + v * dt  # unwrapped positions

    t = np.linspace(0.0, T, steps)
    return t, x_hist, v_hist, s_hist, L, ve


# 4) Условия устойчивости (порог по sigma0) из статьи
def stability_thresholds(se: float, p: SOVMParams):
    """
    Возвращает:
      ve, Vop'(se),
      sigma0_as_max^2  (almost sure stability condition),
      sigma0_ms_max^2  (mean square stability condition).
    """
    ve = float(v_op_plus(np.array([se]), p)[0])
    vp = float(v_op_prime(se, p))

    # almost sure: sigma0^2 <= 8*ve*(beta - sqrt(2*beta*Vop'))
    term_as = p.beta - math.sqrt(max(0.0, 2.0 * p.beta * vp))
    sigma2_as = 8.0 * ve * term_as

    # mean square: sigma0^2 <= (4*ve*Vop'/beta)*(beta - 2*Vop')
    term_ms = p.beta - 2.0 * vp
    sigma2_ms = (4.0 * ve * vp / p.beta) * term_ms if p.beta > 0 else float("nan")

    return ve, vp, sigma2_as, sigma2_ms


# 5) Графики
def ensure_outdir(outdir: str):
    os.makedirs(outdir, exist_ok=True)

def plot_trajectories(t, x_hist, title: str, outpath: str):
    plt.figure()
    for n in range(x_hist.shape[1]):
        plt.plot(t, x_hist[:, n], linewidth=0.7)
    plt.xlabel("t, s")
    plt.ylabel("x, m (unwrapped)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_speeds(t, v_hist, veh_ids, title: str, outpath: str):
    plt.figure()
    for n in veh_ids:
        plt.plot(t, v_hist[:, n], label=f"veh {n}")
    plt.xlabel("t, s")
    plt.ylabel("v, m/s")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_macro_flow(t, v_hist, L: float, title: str, outpath: str):
    """
    Макропоказатели на кольце:
      rho = N/L (постоянно),
      q(t) = rho * mean(v(t)).
    """
    N = v_hist.shape[1]
    rho = N / L
    mean_v = v_hist.mean(axis=1)
    q = rho * mean_v

    plt.figure()
    plt.plot(t, q)
    plt.xlabel("t, s")
    plt.ylabel("q(t), 1/s (veh/s)")
    plt.title(title + f" | rho={rho:.4f} veh/m")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_stability_diagram(p: SOVMParams, mode: str, se_min=10, se_max=70, sigma0_max=2.0, outpath: str = ""):
    """
    mode: "almost_sure" или "mean_square"
    Строим картинку "stable/unstable" в координатах (se, sigma0).
    """
    se_vals = np.linspace(se_min, se_max, 241)
    sig_vals = np.linspace(0.0, sigma0_max, 241)

    stable = np.zeros((len(sig_vals), len(se_vals)), dtype=float)

    for j, se in enumerate(se_vals):
        ve, vp, sigma2_as, sigma2_ms = stability_thresholds(float(se), p)
        if mode == "almost_sure":
            thr = math.sqrt(max(0.0, sigma2_as))
        elif mode == "mean_square":
            thr = math.sqrt(max(0.0, sigma2_ms))
        else:
            raise ValueError("mode must be 'almost_sure' or 'mean_square'")
        stable[:, j] = (sig_vals <= thr).astype(float)

    plt.figure()
    plt.imshow(
        stable,
        origin="lower",
        extent=(se_min, se_max, 0.0, sigma0_max),
        aspect="auto",
        interpolation="nearest",
    )
    plt.xlabel("Equilibrium space headway se, m")
    plt.ylabel("sigma0, sqrt(m)/s")
    plt.title(f"Stability diagram ({mode})")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def monte_carlo_speed_band(
    N: int,
    se: float,
    T: float,
    dt: float,
    p: SOVMParams,
    veh_id: int,
    runs: int = 200,
    seed0: int = 0,
):
    """
    Monte-Carlo: храним только v(t) для одной машины veh_id, чтобы было дёшево по памяти.
    """
    steps = int(T / dt) + 1
    V = np.zeros((runs, steps), dtype=float)

    for r in range(runs):
        t, x_hist, v_hist, s_hist, L, ve = simulate_sovm_ring(
            N=N, se=se, T=T, dt=dt, p=p, stochastic=True, seed=seed0 + r, perturb=True
        )
        V[r, :] = v_hist[:, veh_id]
    return t, V, L, ve

def plot_speed_ci(t, V_runs, title: str, outpath: str):
    mean = V_runs.mean(axis=0)
    lo = np.quantile(V_runs, 0.05, axis=0)
    hi = np.quantile(V_runs, 0.95, axis=0)

    plt.figure()
    plt.plot(t, mean, label="mean")
    plt.plot(t, lo, label="5%")
    plt.plot(t, hi, label="95%")
    plt.xlabel("t, s")
    plt.ylabel("v, m/s")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_speed_hist_at_time(t, V_runs, t0: float, title: str, outpath: str):
    k = int(np.argmin(np.abs(t - t0)))
    samples = V_runs[:, k]

    plt.figure()
    plt.hist(samples, bins=20)
    plt.xlabel("v, m/s")
    plt.ylabel("frequency")
    plt.title(title + f" (t={t[k]:.1f}s)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# 6) Запуск эксперимента
def main():
    outdir = "out_sovm"
    ensure_outdir(outdir)

    # Параметры из раздела про диаграммы устойчивости (пример)
    # beta=0.5 1/s, v0=25 m/s, sc=20 m, alpha=2.
    base = SOVMParams(v0=25.0, sc=20.0, alpha=2.0, beta=0.5, sigma0=1.0, veh_length=5.0)

    # Эксперимент: N=50, se=18m, T=300s, dt=0.1s
    N = 50
    se = 18.0
    T = 300.0
    dt = 0.1

    # (A) Детерминированный OVM (sigma0=0)
    p_det = SOVMParams(**{**base.__dict__, "sigma0": 0.0})
    t, x_det, v_det, s_det, L, ve = simulate_sovm_ring(N, se, T, dt, p_det, stochastic=False, seed=1, perturb=True)

    plot_trajectories(t, x_det, "OVM (sigma0=0): trajectories", os.path.join(outdir, "traj_ovm.png"))
    plot_speeds(t, v_det, veh_ids=[0, 10, 20, 30, 40], title="OVM (sigma0=0): speeds", outpath=os.path.join(outdir, "speed_ovm.png"))
    plot_macro_flow(t, v_det, L, "OVM (sigma0=0): macro flow q(t)", os.path.join(outdir, "q_ovm.png"))

    # (B) Стохастический SOVM (sigma0=1)
    t, x_sto, v_sto, s_sto, L, ve = simulate_sovm_ring(N, se, T, dt, base, stochastic=True, seed=1, perturb=True)

    plot_trajectories(t, x_sto, "SOVM (sigma0=1): trajectories", os.path.join(outdir, "traj_sovm.png"))
    plot_speeds(t, v_sto, veh_ids=[0, 10, 20, 30, 40], title="SOVM (sigma0=1): speeds", outpath=os.path.join(outdir, "speed_sovm.png"))
    plot_macro_flow(t, v_sto, L, "SOVM (sigma0=1): macro flow q(t)", os.path.join(outdir, "q_sovm.png"))

    # Проверим численно порог mean-square устойчивости при se=18
    ve, vp, sigma2_as, sigma2_ms = stability_thresholds(se, base)
    print("=== Stability check at se=18m ===")
    print(f"ve = {ve:.4f} m/s, Vop'(se)={vp:.4f} 1/s")
    print(f"almost sure sigma0^2 threshold: {sigma2_as:.4f} -> sigma0 <= {math.sqrt(max(0.0, sigma2_as)):.4f}")
    print(f"mean square sigma0^2 threshold: {sigma2_ms:.4f} -> sigma0 <= {math.sqrt(max(0.0, sigma2_ms)):.4f}")
    print(f"current sigma0^2 = {base.sigma0**2:.4f}")

    # (C) Диаграммы устойчивости
    plot_stability_diagram(base, mode="almost_sure", outpath=os.path.join(outdir, "stability_almost_sure.png"))
    plot_stability_diagram(base, mode="mean_square", outpath=os.path.join(outdir, "stability_mean_square.png"))

    # (D) Monte-Carlo: доверительные интервалы скорости одной машины + гистограмма в момент t0
    veh_id = 1
    t_mc, V_runs, L, ve = monte_carlo_speed_band(N, se, T, dt, base, veh_id=veh_id, runs=200, seed0=100)
    plot_speed_ci(t_mc, V_runs, f"SOVM: speed band (veh {veh_id}, 5-95%)", os.path.join(outdir, "speed_ci.png"))
    plot_speed_hist_at_time(t_mc, V_runs, t0=65.0, title=f"SOVM: speed histogram (veh {veh_id})", outpath=os.path.join(outdir, "speed_hist_t65.png"))

    print(f"Figures saved to: {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main()
