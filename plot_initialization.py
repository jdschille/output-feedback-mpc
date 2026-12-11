"""Plot the stored initialization and its nominal open-loop phase portrait."""

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

import model as m


ROOT = Path(__file__).parent
TRUTH, ENDPOINT = "#006c73", "#a74720"
TERMINAL_FILL, TERMINAL_EDGE = "#e8eef3", "#58687c"
STYLE = {
    "font.family": "STIXGeneral", "font.size": 12, "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "axes.edgecolor": ".3", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": ".88", "grid.linewidth": .5, "pdf.fonttype": 42,
}


def load_samples():
    return np.asarray(json.loads((ROOT / "data" / "initialization.json").read_text())["states"])


def ellipse(level):
    """Trace a terminal-weight level set in physical coordinates."""
    eigenvalues, eigenvectors = np.linalg.eigh(m.P_f)
    angle = np.linspace(0, 2 * np.pi, 721)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    return m.physical_state((circle * np.sqrt(level / eigenvalues)) @ eigenvectors.T)


def save(fig, name):
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    fig.savefig(destination / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(destination / f"{name}.png", dpi=160, pil_kwargs={"optimize": True})
    plt.close(fig)


def plot_samples(axis, x, y):
    axis.plot(x, y, "o-", ms=6.4, mfc="white", mew=1.1, color=TRUTH, lw=1.8,
              label="True state")
    # The first M physical samples also store the historical estimates.
    axis.plot(x[:-1], y[:-1], "s", ms=2.7, mew=0, color=".22", lw=.85, ls=(0, (3, 3)),
              zorder=3, label="Stored historical estimate")
    axis.plot(x[-1], y[-1], "D", ms=7.6, mec="white", mew=.8, color=ENDPOINT, zorder=6,
              label="True state at MPC start")


def plot_history(states):
    time = m.sampling_time * np.arange(-m.M, 1)
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 6.6), sharex=True, layout="constrained")
    for axis, values, nominal in zip(axes[:2], states.T, m.p_ss, strict=True):
        plot_samples(axis, time, values)
        axis.axhline(nominal, color=".3", lw=.9, ls=(0, (4, 3)), label="Equilibrium")
        axis.tick_params(axis="x", bottom=False)
    axes[0].axhline(m.state_bounds[0, 0], color=".50", lw=.9, ls=":", label="Constraint")
    axes[0].set(ylabel=r"$C_A$ [mol/L]", ylim=(.1185, .147),
                yticks=(.120, .125, .130, .135, .140, .145))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[0].text(.5, .73, "The historical estimates coincide with the true samples",
                 ha="center", color=".27", transform=axes[0].transAxes)
    axes[1].set(ylabel=r"$T_R$ [K]", ylim=(374.3, 378.2), yticks=(374.5, 375.5, 376.5, 377.5))

    # The M historical input holds end at the first optimized input.
    lower, upper = m.coolant_bounds
    axes[2].stairs(np.full(m.M, m.T_c_ss), time, baseline=None, color=TRUTH, lw=2.2)
    axes[2].axhline(m.T_c_ss, color=".3", lw=.85, ls=(0, (4, 3)))
    for limit in m.coolant_bounds:
        axes[2].axhline(limit, color=".50", lw=.9, ls=":")
    axes[2].text(.5, .61, f"All {m.M} intervals at the equilibrium input",
                 ha="center", color=".27", transform=axes[2].transAxes)
    ticks = time[::2]
    axes[2].set(ylabel=r"$T_c$ [K]", ylim=(lower - 1, upper + 1), yticks=(lower, m.T_c_ss, upper),
                xlabel="Time relative to closed-loop MPC start [min]",
                xlim=(time[0] - .015, time[-1] + .015), xticks=ticks,
                xticklabels=[f"{t:.1f}".replace("-", "\N{MINUS SIGN}") if t else "0" for t in ticks])
    fig.align_ylabels()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               frameon=False, handlelength=2.5, columnspacing=1.8)
    save(fig, "cstr_initialization_history_extended")


def plot_streamlines(axis, lower, upper, density, *, closeup=False):
    concentration, temperature = np.linspace(lower, upper, 121).T
    c, t = np.meshgrid(concentration, temperature)
    # Streamplot takes physical rates on the physical grid.
    rates = m.physical_rhs.map(c.size)(np.vstack((c.ravel(), t.ravel())), m.T_c_ss, 0.0)
    dc, dt = rates.full().reshape(2, *c.shape)
    axis.streamplot(concentration, temperature, dc, dt, density=density, color="#b4b4b4",
                    linewidth=.48, arrowsize=.69, zorder=.8)
    if closeup:
        # Seed the outward winding near the equilibrium.
        axis.streamplot(concentration, temperature, dc, dt,
                        start_points=[m.p_ss + [.00035, 0]], integration_direction="forward",
                        broken_streamlines=False, maxlength=1.5, color="#a6a6a6",
                        linewidth=.54, arrowsize=.69, zorder=.8)


def plot_phase(states):
    terminal = ellipse(m.c_f)
    neighborhood = ellipse(m.certificate["proof"]["regularity_radius"]**2)
    lower, upper = m.state_bounds
    local = np.vstack((terminal, states[-2:]))
    zoom_pad = np.array([.0012, .14])
    zoom_lower, zoom_upper = local.min(axis=0) - zoom_pad, local.max(axis=0) + zoom_pad

    fig, (overview, closeup) = plt.subplots(1, 2, figsize=(11.2, 5.25), layout="constrained")
    for axis in (overview, closeup):
        axis.set(xlabel=r"$C_A$ [mol/L]", ylabel=r"$T_R$ [K]")
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axis.add_patch(Rectangle(lower, *(upper - lower), facecolor="none", edgecolor=".42",
                                 lw=.85, label=r"State constraint box $\mathbb{X}$"))
        axis.fill(*terminal.T, facecolor=TERMINAL_FILL + "80", edgecolor=TERMINAL_EDGE, lw=1.2,
                  label=r"Terminal set $\mathbb{X}_f$")
        axis.plot(*neighborhood.T, color=TERMINAL_EDGE, lw=1.3, ls=(0, (4, 2.4)),
                  label=r"Boundary of $\mathcal{N}$ (excluded)")
        plot_samples(axis, *states.T)
        axis.plot(*states[0], "o", mfc="none", mec=TRUTH, mew=1.2, ms=11, zorder=5,
                  label="Initialization start")
        axis.plot(*m.p_ss, "+", color=".18", mew=1.4, ms=9, zorder=5, label="Equilibrium")

    for axis, segments in ((overview, (2, 11)), (closeup, (len(states) - 2,))):
        for i in segments:
            start, end = states[i:i + 2]
            axis.annotate("", xy=start + .80 * (end - start), xytext=start + .26 * (end - start),
                          zorder=4, arrowprops=dict(arrowstyle="-|>", color=TRUTH, lw=1.15,
                                                    shrinkA=0, shrinkB=0, mutation_scale=13))
    overview.set(title="Full initialization", xlim=(lower[0] - .0018, upper[0] + .0018),
                 ylim=(lower[1] - .38, upper[1] + .38), xticks=np.linspace(lower[0], upper[0], 6),
                 yticks=np.linspace(lower[1], upper[1], 6))
    closeup.set(title="Near the equilibrium",
                xlim=(zoom_lower[0], zoom_upper[0]), ylim=(zoom_lower[1], zoom_upper[1]))
    plot_streamlines(overview, lower, upper, density=.76)
    plot_streamlines(closeup, zoom_lower, zoom_upper, density=.98, closeup=True)
    handles, labels = overview.get_legend_handles_labels()
    order = ("True state", "Stored historical estimate", "Initialization start",
             "True state at MPC start", "Equilibrium", r"State constraint box $\mathbb{X}$",
             r"Terminal set $\mathbb{X}_f$", r"Boundary of $\mathcal{N}$ (excluded)")
    legend = [handles[labels.index(label)] for label in order]
    legend.append(Line2D([], [], color="#b4b4b4", lw=.9))
    fig.legend(legend, (*order, rf"Nominal open loop ($T_c={m.T_c_ss:g}$ K, $w=0$)"),
               loc="outside upper center", ncol=5, frameon=False, fontsize=11,
               handlelength=1.65, columnspacing=1.05)
    save(fig, "cstr_initialization_phase_portrait_streamlines")


def main():
    plt.switch_backend("Agg")
    states = load_samples()
    with plt.rc_context(STYLE):
        plot_history(states)
        plot_phase(states)


if __name__ == "__main__":
    main()
