"""
NUMA41 final project: a pendulum with an obstacle

Running this file prints the tables of the report and saves its figures
in the folder "figures".
"""

import os
from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipj, ellipk, ellipkinc

G = 9.81
L = 1.0
ALPHA_START = np.pi / 2
OMEGA_START = 0.0
ALPHA_OBST = -np.pi / 6
T_END = 5.0

STEP_SIZE = 0.001
STEP_SIZES = [0.032, 0.016, 0.008, 0.004, 0.002, 0.001]

ITERATION_TOLERANCE = 1e-12
MAX_ITERATIONS = 200
TIME_TOLERANCE = 1e-8

Solution = namedtuple("Solution", "t alpha omega impacts iterations")


def f(t, y):
    """Right-hand side of y' = f(t, y) with y = (alpha, omega)."""
    alpha, omega = y
    return np.array([omega, -G / L * np.sin(alpha)])


def energy(alpha, omega):
    return omega**2 / 2 - G / L * np.cos(alpha)


def max_norm(v):
    return np.max(np.abs(v))


# --- Tasks 1-3: one time step ---

def euler_step(t, y, h):
    return y + h * f(t, y)


def newton_update(t, y, h, z):
    """One Newton iteration for the system F(z) = 0."""
    F = z - y - h / 2 * (f(t, y) + f(t + h, z))
    J = np.array([[1, -h / 2],
                  [h * G / (2 * L) * np.cos(z[0]), 1]])
    return z + np.linalg.solve(J, -F)


def fixed_point_update(t, y, h, z):
    """One fixed-point iteration."""
    return y + h / 2 * (f(t, y) + f(t + h, z))


def trapezoidal_step(t, y, h, update=newton_update):
    """Return the next solution point and the number of iterations."""
    z = euler_step(t, y, h)
    for iteration in range(1, MAX_ITERATIONS + 1):
        z_old = z
        z = update(t, y, h, z_old)
        if max_norm(z - z_old) < ITERATION_TOLERANCE:
            return z, iteration
    raise RuntimeError(f"no convergence in {MAX_ITERATIONS} iterations")


# --- Tasks 6 and 13: interpolation ---

class Polynomial:
    """p(t) = c_0 + c_1 (t - t_ref) + c_2 (t - t_ref)^2 + ...

    The coefficients are vectors, so p(t) = (p_alpha(t), p_omega(t)).
    """

    def __init__(self, t_ref, coefficients):
        self.t_ref = t_ref
        self.coefficients = coefficients

    def __call__(self, t):
        s = t - self.t_ref
        p_alpha = sum(c[0] * s**k for k, c in enumerate(self.coefficients))
        p_omega = sum(c[1] * s**k for k, c in enumerate(self.coefficients))
        return np.array([p_alpha, p_omega])


def interpolate(t_nodes, y_nodes):
    """Quadratic polynomial through three solution points."""
    t0, t1, t2 = t_nodes
    y0, y1, y2 = y_nodes
    d1 = (y1 - y0) / (t1 - t0)
    d2 = (y2 - y1) / (t2 - t1)
    c = (d2 - d1) / (t2 - t0)
    b = d1 + c * (t1 - t0)
    return Polynomial(t1, [y1, b, c])


def collocation_polynomial(t_nodes, y_nodes):
    """Hermite polynomial through two points of the trapezoidal rule."""
    t0, t1 = t_nodes
    y0, y1 = y_nodes
    f0, f1 = f(t0, y0), f(t1, y1)
    return Polynomial(t0, [y0, f0, (f1 - f0) / (2 * (t1 - t0))])


def cubic_hermite(t_nodes, y_nodes):
    """Hermite polynomial through two arbitrary points."""
    t0, t1 = t_nodes
    y0, y1 = y_nodes
    f0, f1 = f(t0, y0), f(t1, y1)
    h = t1 - t0
    d = (y1 - y0) / h
    return Polynomial(t0, [y0, f0, (3 * d - 2 * f0 - f1) / h, (f0 + f1 - 2 * d) / h**2])


# --- Tasks 7-11: time integration with impacts ---

def find_impact(p, t_start, t_end, alpha_obst):
    """Time in [t_start, t_end] at which p_alpha falls to alpha_obst, or None."""
    alpha, b, c = [coefficient[0] for coefficient in p.coefficients]
    distance = alpha - alpha_obst
    discriminant = b**2 - 4 * c * distance
    if discriminant < 0:
        return None

    q = -(b + np.copysign(np.sqrt(discriminant), b)) / 2
    solutions = []
    if c != 0:
        solutions.append(q / c)
    if q != 0:
        solutions.append(distance / q)

    for s in solutions:
        t = p.t_ref + s
        in_interval = t_start - TIME_TOLERANCE <= t <= t_end + TIME_TOLERANCE
        is_falling = b + 2 * c * s < 0
        if in_interval and is_falling:
            return t
    return None


def impact_in_last_step(times, states, alpha_obst, hermite):
    """Interpolate the newest points; return (t_obst, alpha_obst, omega_obst) or None."""
    if hermite:
        p = collocation_polynomial(times[-2:], states[-2:])
        t_start = times[-2]
    elif len(times) >= 3:
        p = interpolate(times[-3:], states[-3:])
        t_start = times[0] if len(times) == 3 else times[-2]
    else:
        return None

    t_obst = find_impact(p, t_start, times[-1], alpha_obst)
    if t_obst is None:
        return None
    alpha, omega = p(t_obst)
    return t_obst, alpha, omega


def solve(h, t_end=T_END, alpha_obst=ALPHA_OBST, update=newton_update, hermite=False):
    """Integrate the pendulum on [0, t_end] with step size h.

    alpha_obst=None solves the problem without the obstacle,
    hermite=True uses the better interpolation of Task 13.
    """
    if h <= 0:
        raise ValueError("the step size h must be positive")

    times = [0.0]
    states = [np.array([ALPHA_START, OMEGA_START])]
    iterations = []
    impacts = []
    run_start = 0

    while t_end - times[-1] > TIME_TOLERANCE:
        t, y = times[-1], states[-1]
        step = min(h, t_end - t)
        y_new, iteration_count = trapezoidal_step(t, y, step, update)
        times.append(t + step)
        states.append(y_new)
        iterations.append(iteration_count)

        if alpha_obst is None:
            continue
        impact = impact_in_last_step(times[run_start:], states[run_start:], alpha_obst, hermite)
        if impact:
            impacts.append(impact)
            t_obst, alpha, omega = impact
            while times[-1] >= t_obst:
                times.pop()
                states.pop()
            times += [t_obst, t_obst]
            states += [np.array([alpha, omega]), np.array([alpha, -omega])]
            run_start = len(times) - 1

    alpha, omega = np.array(states).T
    return Solution(np.array(times), alpha, omega, np.array(impacts), np.array(iterations))


# --- Exact solution ---

FREQUENCY = np.sqrt(G / L)
MODULUS = np.sin(ALPHA_START / 2)
QUARTER_PERIOD = ellipk(MODULUS**2) / FREQUENCY


def exact_solution(t):
    """Exact alpha(t) and omega(t) without obstacle."""
    sn, cn, _, _ = ellipj(FREQUENCY * (t + QUARTER_PERIOD), MODULUS**2)
    return np.array([2 * np.arcsin(MODULUS * sn), 2 * MODULUS * FREQUENCY * cn])


def exact_impact_time():
    """Exact time of the first impact."""
    phi = np.arcsin(np.sin(-ALPHA_OBST / 2) / MODULUS)
    return QUARTER_PERIOD + ellipkinc(phi, MODULUS**2) / FREQUENCY


def exact_omega_obst():
    """Exact angular velocity before every impact."""
    return -np.sqrt(2 * G / L * (np.cos(ALPHA_OBST) - np.cos(ALPHA_START)))


def errors_without_obstacle(solution):
    alpha, omega = exact_solution(solution.t)
    return np.abs(solution.alpha - alpha), np.abs(solution.omega - omega)


# --- Tables of the report ---

def print_convergence(step_sizes, errors):
    """Print each error with its order log2(error(2h) / error(h))."""
    print("      h" + "".join(f"{name:>20}  order" for name in errors))
    for i, h in enumerate(step_sizes):
        row = f"{h:7}"
        for values in errors.values():
            order = f"{np.log2(values[i - 1] / values[i]):.2f}" if i > 0 else "--"
            row += f"{values[i]:20.2e}  {order:>5}"
        print(row)


def table_iteration_errors():
    t, y = 0.2, exact_solution(0.2)
    print(f"\nTable 1: errors of the iterations for one step from t = {t}, "
          f"y = ({y[0]:.4f}, {y[1]:.4f})")
    for h in [0.2, 0.01]:
        y_next, _ = trapezoidal_step(t, y, h)
        rho = h / 2 * np.sqrt(G / L * np.abs(np.cos(y_next[0])))
        print(f"h = {h}, rho = {rho:.3f}")
        print("  k   Newton  fixed point")
        newton = fixed_point = euler_step(t, y, h)
        for k in range(7):
            print(f"  {k}  {max_norm(newton - y_next):.1e}  {max_norm(fixed_point - y_next):.1e}")
            newton = newton_update(t, y, h, newton)
            fixed_point = fixed_point_update(t, y, h, fixed_point)


def table_iteration_counts():
    print("\nTable 2: iterations per time step without obstacle (mean, maximum)")
    for h in [0.6, 0.5, 0.1, 0.01, 0.001]:
        for name, update in [("Newton", newton_update), ("fixed point", fixed_point_update)]:
            try:
                iterations = solve(h, alpha_obst=None, update=update).iterations
                result = f"{np.mean(iterations):5.2f}  {np.max(iterations):3}"
            except RuntimeError as error:
                result = error
            print(f"  h = {h:<5}  {name:11}  {result}")


def table_errors_without_obstacle():
    errors = {"alpha": [], "omega": [], "energy": []}
    for h in STEP_SIZES:
        solution = solve(h, alpha_obst=None)
        alpha_errors, omega_errors = errors_without_obstacle(solution)
        errors["alpha"].append(np.max(alpha_errors))
        errors["omega"].append(np.max(omega_errors))
        errors["energy"].append(max_norm(energy(solution.alpha, solution.omega)))
    print("\nTable 3: largest errors without obstacle")
    print_convergence(STEP_SIZES, errors)

    solution = solve(STEP_SIZE, alpha_obst=None)
    alpha, omega = exact_solution(T_END)
    print(f"y(5) = ({solution.alpha[-1]:.6f}, {solution.omega[-1]:.6f}) for h = {STEP_SIZE}, "
          f"exact ({alpha:.6f}, {omega:.6f})")
    print(f"period {4 * QUARTER_PERIOD:.3f}")


def impact_errors(h, hermite=False):
    """Errors of t_obst (first and fourth impact) and omega_obst (first impact)."""
    t_obst, _, omega_obst = solve(h, hermite=hermite).impacts.T
    t_1 = exact_impact_time()
    return np.abs([t_obst[0] - t_1, t_obst[3] - 7 * t_1, omega_obst[0] - exact_omega_obst()])


def largest_step_size_with_four_impacts():
    low, high = 0.05, 0.055
    while high - low > 1e-5:
        middle = (low + high) / 2
        if len(solve(middle).impacts) == 4:
            low = middle
        else:
            high = middle
    return low


def table_impact_errors():
    three_points = np.transpose([impact_errors(h) for h in STEP_SIZES])
    hermite = np.transpose([impact_errors(h, hermite=True) for h in STEP_SIZES])
    names = ["t_obst (1st)", "t_obst (4th)", "omega_obst (1st)"]
    print("\nTable 4: errors of the impact data")
    print_convergence(STEP_SIZES, dict(zip(names, three_points)))
    print(f"all four impacts are found up to h = {largest_step_size_with_four_impacts():.4f}")
    difference = max_norm(three_points[:2] / hermite[:2] - 1)
    print(f"with Hermite interpolation the errors of t_obst differ by at most {difference:.1%}")


def table_impacts():
    solution = solve(STEP_SIZE)
    omega_exact = exact_omega_obst()
    print(f"\nTable 5: impacts for h = {STEP_SIZE} (exact omega_obst = {omega_exact:.8f})")
    print("      t_obst       exact     error     alpha_obst   omega_obst     error")
    for i, (t, alpha, omega) in enumerate(solution.impacts):
        t_exact = (2 * i + 1) * exact_impact_time()
        print(f"  {t:.8f}  {t_exact:.8f}  {t - t_exact:+.1e}  "
              f"{alpha:.10f}  {omega:.8f}  {omega - omega_exact:+.1e}")
    print(f"{len(solution.iterations)} time steps, "
          f"at most {np.max(solution.iterations)} Newton iterations per step")


def interpolation_error(p, t_start, t_end):
    t = np.linspace(t_start, t_end, 41)
    return max_norm(p(t)[0] - exact_solution(t)[0])


def table_interpolation_errors():
    step_sizes = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    errors = {"three points": [], "Hermite": []}
    for h in step_sizes:
        t = np.arange(0, exact_impact_time(), h)
        y = exact_solution(t).T
        quadratic_errors = []
        hermite_errors = []
        for n in range(1, len(t) - 1):
            quadratic = interpolate(t[n - 1:n + 2], y[n - 1:n + 2])
            hermite = cubic_hermite(t[n:n + 2], y[n:n + 2])
            quadratic_errors.append(interpolation_error(quadratic, t[n], t[n + 1]))
            hermite_errors.append(interpolation_error(hermite, t[n], t[n + 1]))
        errors["three points"].append(max(quadratic_errors))
        errors["Hermite"].append(max(hermite_errors))
    print("\nTable 6: largest interpolation error of alpha for exact points")
    print_convergence(step_sizes, errors)


def table_energy_change():
    print("\nTable 7: mean energy change per impact and largest alpha for t in [0, 200]")
    for h in [0.01, 0.02]:
        for name, hermite in [("three points", False), ("Hermite", True)]:
            solution = solve(h, t_end=200, hermite=hermite)
            _, alpha_obst, omega_obst = solution.impacts.T
            energy_change = np.mean(np.diff(energy(alpha_obst, omega_obst)))
            print(f"  h = {h}  {name:12}  {energy_change:+.2e}  {np.max(solution.alpha[1:]):.6f}"
                  f"  ({len(alpha_obst)} impacts)")


# --- Figures of the report ---

PLOT_STYLE = {
    "figure.dpi": 100,
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "font.size": 9,
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
}


def save_figure(fig, name):
    os.makedirs("figures", exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"figures/{name}.pdf")
    plt.close(fig)


def figure_without_obstacle():
    """Figure 1"""
    t = np.linspace(0, T_END, 1000)
    alpha, omega = exact_solution(t)
    solution = solve(0.01, alpha_obst=None)

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2))
    (ax_solution, ax_phase), (ax_error, ax_energy) = axes

    ax_solution.plot(t, alpha, "C0", lw=1, label=r"$\alpha$ exact")
    ax_solution.plot(t, omega, "C3", lw=1, label=r"$\omega$ exact")
    ax_solution.plot(solution.t[::10], solution.alpha[::10], "C0o", ms=2.5,
                     label=r"$\alpha$, $h=0.01$")
    ax_solution.plot(solution.t[::10], solution.omega[::10], "C3s", ms=2.5,
                     label=r"$\omega$, $h=0.01$")
    ax_solution.set(title="(a) solution components", xlabel="$t$", ylim=(-5.2, 8.6))
    ax_solution.legend(loc="upper center", ncol=2)

    ax_phase.plot(alpha, omega, color="0.6", lw=3, label="exact")
    ax_phase.plot(solution.alpha, solution.omega, "C0", lw=1, label="trapezoidal, $h=0.01$")
    ax_phase.plot(ALPHA_START, OMEGA_START, "ko", ms=4)
    ax_phase.annotate("start", xy=(ALPHA_START, OMEGA_START),
                      xytext=(-26, 9), textcoords="offset points")
    ax_phase.set(title="(b) phase plot", xlabel=r"$\alpha$", ylabel=r"$\omega$")
    ax_phase.legend(loc="center", bbox_to_anchor=(0.4, 0.5))

    for h, color in [(0.04, "C1"), (0.02, "C2"), (0.01, "C0")]:
        solution = solve(h, alpha_obst=None)
        error = np.maximum(*errors_without_obstacle(solution))
        ax_error.semilogy(solution.t, error, color, label=f"$h={h}$")
        ax_energy.plot(solution.t, energy(solution.alpha, solution.omega), color,
                       label=f"$h={h}$")
    ax_error.set(title=r"(c) error $\|y_h(t_n)-y(t_n)\|_\infty$", xlabel="$t$", ylim=(1e-6, 0.1))
    ax_error.legend(loc="lower right")
    ax_energy.set(title=r"(d) energy $E=\omega^2/2-(g/l)\cos\alpha$ (exact: 0)", xlabel="$t$",
                  ylim=(-0.016, 0.0055))
    ax_energy.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_energy.legend(loc="upper center", ncol=3, columnspacing=1, handlelength=1.3)

    save_figure(fig, "fig_free")


def figure_first_impact():
    """Figure 2"""
    solution = solve(0.2, alpha_obst=None)
    n = np.argmax(solution.alpha < ALPHA_OBST) - 1
    t_nodes = solution.t[n - 1:n + 2]
    y_nodes = np.transpose([solution.alpha, solution.omega])[n - 1:n + 2]
    p = interpolate(t_nodes, y_nodes)
    t_obst = find_impact(p, t_nodes[1], t_nodes[2], ALPHA_OBST)
    alpha_obst, omega_obst = p(t_obst)
    print(f"\nFigure 2: t_obst = {t_obst:.4f}, omega_obst = {omega_obst:.4f} for h = 0.2, "
          f"exact {exact_impact_time():.4f} and {exact_omega_obst():.4f}")

    t_exact = np.linspace(t_nodes[0] - 0.04, t_nodes[2] + 0.04, 300)
    t_polynomial = np.linspace(t_nodes[0], t_nodes[2], 200)
    t_last_step = np.linspace(t_nodes[1], t_nodes[2], 100)

    fig, (ax_alpha, ax_omega) = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for i, (ax, name) in enumerate([(ax_alpha, r"\alpha"), (ax_omega, r"\omega")]):
        ax.plot(t_exact, exact_solution(t_exact)[i], color="0.65", lw=3,
                label="exact (free pendulum)")
        ax.plot(t_polynomial, p(t_polynomial)[i], "C0:", lw=1)
        ax.plot(t_last_step, p(t_last_step)[i], "C0", lw=1.6, label=f"$p_{name}(t)$")
        ax.plot(t_nodes, y_nodes[:, i], "ko", ms=4, label="$y_{n-1},y_n,y_{n+1}$")
        ax.set(xlabel="$t$", ylabel=f"${name}$")

    ax_alpha.axhline(ALPHA_OBST, color="C3", lw=0.8, ls="--")
    ax_alpha.plot(t_obst, alpha_obst, "C3x", ms=7, mew=1.8, label=r"$t_{\rm obst}$")
    ax_alpha.text(t_nodes[0] - 0.02, ALPHA_OBST + 0.04, r"$\alpha_{\rm obst}$", color="C3")
    ax_alpha.set_title(r"solve $p_\alpha(t)=\alpha_{\rm obst}$ in $[t_n,t_{n+1}]$")
    ax_alpha.legend(loc="upper right", fontsize=7)

    ax_omega.plot(t_obst, omega_obst, "C3o", ms=5,
                  label=r"$\omega_{\rm obst}=p_\omega(t_{\rm obst})$")
    ax_omega.plot(t_obst, -omega_obst, "C3o", ms=5, mfc="white",
                  label=r"restart value $-\omega_{\rm obst}$")
    ax_omega.set_title(r"$\omega_{\rm obst}$ from $p_\omega$; restart with $-\omega_{\rm obst}$")
    ax_omega.legend(loc="upper left", fontsize=7)

    save_figure(fig, "fig_interp")


def figure_with_obstacle():
    """Figure 3"""
    solution = solve(STEP_SIZE)
    free = solve(STEP_SIZE, alpha_obst=None)
    t_obst, alpha_obst, omega_obst = solution.impacts.T

    free_line = {"color": "0.65", "ls": "--", "lw": 1, "label": "without obstacle"}
    line = {"color": "C0", "label": "with obstacle"}
    before = {"color": "C3", "marker": "o", "ms": 4, "ls": ""}
    after = {**before, "mfc": "white"}

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4))
    (ax_alpha, ax_omega), (ax_phase, ax_geometry) = axes

    ax_alpha.plot(free.t, free.alpha, **free_line)
    ax_alpha.plot(solution.t, solution.alpha, **line)
    ax_alpha.axhline(ALPHA_OBST, color="C3", lw=0.8, ls=":")
    ax_alpha.plot(t_obst, alpha_obst, **before)
    for i, t in enumerate(t_obst, start=1):
        ax_alpha.annotate(f"$t_{i}$", xy=(t, ALPHA_OBST), xytext=(0, -13),
                          textcoords="offset points", ha="center")
    ax_alpha.text(-0.14, ALPHA_OBST + 0.06, r"$\alpha_{\rm obst}$", color="C3")
    ax_alpha.set(title=r"(a) angle $\alpha(t)$", xlabel="$t$", ylabel=r"$\alpha$",
                 ylim=(-1.75, 2.45))
    ax_alpha.legend(loc="upper center", ncol=2, columnspacing=1, handlelength=1.6)

    ax_omega.plot(free.t, free.omega, **free_line)
    ax_omega.plot(solution.t, solution.omega, **line)
    ax_omega.plot(t_obst, omega_obst, **before)
    ax_omega.plot(t_obst, -omega_obst, **after)
    ax_omega.set(title=r"(b) angular velocity $\omega(t)$", xlabel="$t$", ylabel=r"$\omega$")

    ax_phase.plot(free.alpha, free.omega, **free_line)
    ax_phase.plot(solution.alpha, solution.omega, **line)
    ax_phase.plot(alpha_obst, omega_obst, **before,
                  label=r"$(\alpha_{\rm obst},\omega_{\rm obst})$")
    ax_phase.plot(alpha_obst, -omega_obst, **after,
                  label=r"$(\alpha_{\rm obst},-\omega_{\rm obst})$")
    speed_1, speed_2 = np.sqrt(2 * G / L * np.cos([0.55, 0.95]))
    arrow = {"arrowstyle": "->", "color": "C0", "lw": 1.2}
    ax_phase.annotate("", xytext=(0.95, -speed_2), xy=(0.55, -speed_1), arrowprops=arrow)
    ax_phase.annotate("", xytext=(0.55, speed_1), xy=(0.95, speed_2), arrowprops=arrow)
    ax_phase.set(title="(c) phase plot", xlabel=r"$\alpha$", ylabel=r"$\omega$")
    ax_phase.legend(loc="center", bbox_to_anchor=(0.62, 0.5), fontsize=7)

    plot_geometry(ax_geometry, solution)
    save_figure(fig, "fig_obstacle")


def position(alpha):
    return L * np.sin(alpha), -L * np.cos(alpha)


def plot_geometry(ax, solution):
    """Figure 3 (d)"""
    ax.plot(*position(np.linspace(-np.pi / 2, ALPHA_OBST, 40)), ":", color="0.6")
    ax.plot(*position(np.linspace(ALPHA_OBST, ALPHA_START, 100)), "C0", lw=1)

    for t, gray in [(0, "0.2"), (0.2, "0.45"), (0.4, "0.6"), (0.6, "0.75")]:
        x, y = position(np.interp(t, solution.t, solution.alpha))
        ax.plot([0, x], [0, y], color=gray, lw=1)
        ax.plot(x, y, "o", color=gray, ms=5)
        ax.annotate(f"$t={t}$", (1.04 * x, 1.04 * y), fontsize=7,
                    ha="left" if x > 0.3 else "center", va="top")

    x, y = position(ALPHA_OBST)
    ax.plot([0, x], [0, y], "C3", lw=1)
    ax.plot(x, y, "C3o", ms=5)
    ax.plot([0.9 * x, 1.13 * x], [0.9 * y, 1.13 * y], "k", lw=4, solid_capstyle="butt")
    ax.annotate(f"$t_1={exact_impact_time():.3f}$", xy=(x, y), xytext=(-34, -16),
                textcoords="offset points", fontsize=7, color="C3")
    ax.plot(0, 0, "ks", ms=4)

    ax.set(title="(d) geometry (dotted: blocked by the obstacle)", xlabel="$x$", ylabel="$y$",
           xlim=(-1.25, 1.55), ylim=(-1.3, 0.15), aspect="equal")


def main():
    plt.rcParams.update(PLOT_STYLE)
    table_iteration_errors()
    table_iteration_counts()
    table_errors_without_obstacle()
    figure_without_obstacle()
    figure_first_impact()
    table_impact_errors()
    table_impacts()
    figure_with_obstacle()
    table_interpolation_errors()
    table_energy_change()


if __name__ == "__main__":
    main()
