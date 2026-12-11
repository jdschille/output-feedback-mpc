"""Compare the first-window predictions and the sampled one-step reachable curve."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

import model as m
from controllers import controller
from plot_initialization import ENDPOINT, STYLE, TERMINAL_EDGE, TERMINAL_FILL, TRUTH, ellipse, load_samples, save


REACH, NOMINAL = "#725885", "#294e56"


def first_window(states):
    window = (m.normalized_state(states[0]), np.zeros(m.M),
              m.normalized_output(states[:-1, 1]))
    solutions = []
    for scheme, horizon in (("sequential", m.N_sequential), ("hard", m.N), ("soft", m.N)):
        solution = controller(scheme, N=horizon)(*window)
        if not solution["success"]:
            raise RuntimeError(f"First window failed for {scheme}, N={horizon}: {solution['status']}")
        solutions.append((m.physical_state(solution["x_hat"]),
                          m.physical_state(solution["X_bar"]),
                          m.physical_coolant(solution["U_bar"])))
    return solutions


def plot_prediction(axis, nodes, coolant):
    axis.plot(*nodes.T, color=NOMINAL, lw=1.6, zorder=3)
    offsets = ((0, 9), (-10, 9)) if len(nodes) == 3 else ((-3, 11),)
    for start, end, temperature, offset in zip(nodes[:-1], nodes[1:], coolant, offsets, strict=True):
        step = end - start
        axis.annotate("", xy=start + .67 * step, xytext=start + .37 * step, zorder=4,
                      arrowprops=dict(arrowstyle="-|>", color=NOMINAL, lw=1.35,
                                      shrinkA=0, shrinkB=0, mutation_scale=13))
        axis.annotate(f"{temperature:.2f} K", start + .5 * step, xytext=offset,
                      textcoords="offset points", ha="center", va="bottom",
                      color=NOMINAL, fontsize=10.5, zorder=6)
    axis.plot(*nodes[0], "s", mfc="none", mec=NOMINAL, ms=12.8, mew=1.1, zorder=5)
    axis.plot(*nodes[1:].T, "o", color=NOMINAL, mec="white", ms=5.8, zorder=5)
    axis.annotate("Terminal", nodes[-1], xytext=(10, 4), textcoords="offset points",
                  va="bottom", color=NOMINAL, fontsize=11, zorder=6)
    if len(nodes) == 3:
        axis.annotate("Step 1", nodes[1], xytext=(-1, -14), textcoords="offset points",
                      ha="center", color=NOMINAL, fontsize=11)


def label_feature(axis, label, point, offset, color, *, ha="center"):
    axis.annotate(label, point, xytext=offset, textcoords="offset points", ha=ha,
                  va="center", color=color, fontsize=11, zorder=6,
                  arrowprops=dict(arrowstyle="->", color=color, lw=.7, mutation_scale=9,
                                  shrinkA=4, shrinkB=1))


def plot_reach(axis, reachable, coolant):
    axis.plot(*reachable.T, color=REACH, lw=1.6, zorder=3)
    label_feature(axis, "Sampled one-step reach", reachable[len(reachable) // 2],
                  (24, -7), REACH, ha="left")
    for endpoint, offset, align in ((0, (8, 1), "left"), (-1, (-7, 6), "right")):
        axis.plot(*reachable[endpoint], "o", mfc="white", mec=REACH, ms=5.8, zorder=5)
        axis.annotate(f"{coolant[endpoint]:g} K", reachable[endpoint], color=REACH,
                      xytext=offset, textcoords="offset points", ha=align, va="center")
    # Display the archived interval lower bound rounded down, independent of the samples.
    bound = m.certificate["reachability"]["one_step_terminal_lower"]
    lower = np.floor(bound * 1e6) / 1e6
    axis.text(.96, .08, "Excluded by the interval certificate\n"
              rf"$V_f \geq {lower:.6f} > {m.c_f:g}$",
              ha="right", va="bottom", transform=axis.transAxes, fontsize=11.4, color=".24")


def plot_comparison(truth, solutions):
    # Both sequential horizons use the same standalone MHE endpoint.
    sequential_estimate = solutions[0][0]
    coolant = np.linspace(*m.coolant_bounds, 1201)
    reachable = m.physical_step.map(coolant.size)(sequential_estimate, coolant[None, :], 0.0).full().T
    terminal = ellipse(m.c_f)
    relevant = np.vstack((terminal, reachable, truth, [estimate for estimate, _, _ in solutions],
                          *[nodes for _, nodes, _ in solutions]))
    pad = np.array([.0011, .17])
    lower, upper = relevant.min(axis=0) - pad, relevant.max(axis=0) + pad
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.27), sharex=True, sharey=True, layout="constrained")
    titles = (rf"Sequential MHE–MPC, $N={m.N}$", rf"Sequential MHE–MPC, $N={m.N_sequential}$",
              rf"Hard coupling, $N={m.N}$", rf"Soft coupling, $N={m.N}$")
    panels = [(sequential_estimate, None, None), *solutions]
    for index, (axis, title, (estimate, nodes, inputs)) in enumerate(zip(axes.flat, titles, panels, strict=True)):
        axis.set(title=title, xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
                 xticks=(.136, .139, .142, .145, .148), yticks=(373.5, 374., 374.5, 375., 375.5))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axis.fill(*terminal.T, facecolor=TERMINAL_FILL, edgecolor=TERMINAL_EDGE, lw=1.1)
        axis.plot(*m.p_ss, "+", color=".14", ms=9, mew=1.35, zorder=4)
        if index in (2, 3):
            error = np.stack((truth, estimate))
            axis.plot(*error.T, color=".40", ls=":", lw=1.3, zorder=3)
            if index == 2:
                label_feature(axis, "Estimation error", error.mean(axis=0), (0, -26), ".40")
        if index == 3:
            gap = np.stack((estimate, nodes[0]))
            axis.plot(*gap.T, color=REACH, ls=(0, (4, 2.5)), lw=1.3, zorder=3)
            label_feature(axis, "Soft coupling gap", gap.mean(axis=0), (0, -26), REACH)
            axis.text(.045, .34, "Estimate and truth overlap\nat this scale",
                      transform=axis.transAxes, color=".28", fontsize=11)
        if nodes is None:
            plot_reach(axis, reachable, coolant)
        else:
            plot_prediction(axis, nodes, inputs)
        axis.plot(*estimate, "o", mfc="none", mec=TRUTH, ms=9.8, mew=1.1, zorder=6)
        axis.plot(*truth, "D", color=ENDPOINT, mec="white", mew=.6, ms=6.9, zorder=7)

    legend = (
        Line2D([], [], marker="D", color=ENDPOINT, ls="none", label="True state"),
        Line2D([], [], marker="o", mfc="none", mec=TRUTH, ls="none", label="Estimate"),
        Line2D([], [], marker="s", mfc="none", mec=NOMINAL, ls="none", label="Nominal start"),
        Line2D([], [], marker="o", color=NOMINAL, label="Predicted successor"),
        Line2D([], [], marker="+", color=".14", ls="none", label="Equilibrium"),
        Patch(facecolor=TERMINAL_FILL, edgecolor=TERMINAL_EDGE, label=r"Terminal set $\mathbb{X}_f$"),
    )
    fig.legend(handles=legend, loc="outside upper center", ncol=3, frameon=False,
               fontsize=11, handlelength=2.1, columnspacing=2.2)
    fig.supylabel(r"$T_R$ [K]")
    fig.supxlabel(r"$C_A$ [mol/L]", fontsize=11)
    save(fig, "cstr_first_window_feasibility")


def main():
    plt.switch_backend("Agg")
    states = load_samples()
    with plt.rc_context(STYLE):
        plot_comparison(states[-1], first_window(states))


if __name__ == "__main__":
    main()
