"""Reproduce the manuscript's single-column CSTR recovery figure."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


style = {
    "font.family": "STIXGeneral", "font.size": 8, "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .55, "axes.edgecolor": ".3", "axes.labelpad": 3,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": ".88", "grid.linewidth": .4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
}


def main():
    destination = Path(__file__).with_name("results")
    plt.switch_backend("Agg")
    with np.load(destination / "cstr_recovery.npz") as data, plt.rc_context(style):
        fig, grid = plt.subplots(3, 1, figsize=(3.48, 3.10), sharex=True, layout="constrained")
        fig.get_layout_engine().set(w_pad=2.2/72, h_pad=1.6/72, hspace=.035)
        p_ss = data["p_ss"]
        samples = slice(0, 16)  # Samples 0 through 15 span 0 to 0.75 min.
        for scheme, color, line, marker, size in (
            ("Hard", "#a74720", "-", "s", 4.0),
            ("Soft", "#006c73", (0, (3.4, 1.8)), "o", 2.7),
        ):
            key = f"{scheme.lower()}_N1"
            if data[f"{key}_status"].item() != "complete":
                raise ValueError(f"{scheme} coupling did not complete the recovery")
            time = data[f"{key}_time"][samples]
            truth = data[f"{key}_states"][samples] - p_ss
            estimate = data[f"{key}_estimates"][samples] - p_ss
            coolant = data[f"{key}_inputs"][samples]
            for idx, scale in enumerate((1000.0, 1.0)):
                grid[idx].plot(time, scale * truth[:, idx], color=color, ls=line, lw=1.05,
                               label=f"{scheme}: true state")
                # The smaller soft markers leave the hard squares visible at coincident samples.
                grid[idx].plot(time, scale * estimate[:, idx], color=color, ls="none",
                               marker=marker, mfc="white", mew=.7, ms=size, zorder=4, clip_on=False,
                               label=f"{scheme}: estimate")
            grid[2].step(time, coolant, where="post", color=color, ls=line, lw=1.05)

        grid[0].set(ylabel=r"$C_A-C_A^{\mathrm{ss}}$ [mmol/L]", ylim=(-8.75, .65), yticks=(-8, -4, 0))
        grid[1].set(ylabel=r"$T_R-T_R^{\mathrm{ss}}$ [K]", ylim=(-.24, .225), yticks=(-.2, 0, .2))
        grid[2].set(ylabel=r"$T_c$ [K]", xlabel="Time [min]", ylim=(310.8, 317.5), yticks=(311, 313, 315, 317),
                    xlim=(0, .75), xticks=(0, .15, .30, .45, .60, .75),
                    xticklabels=("0", "0.15", "0.30", "0.45", "0.60", "0.75"))
        grid[2].axhline(data["coolant_upper"].item(), color=".32", lw=.65, ls=":", zorder=1.8)
        for axis in grid[:-1]:
            axis.tick_params(axis="x", bottom=False)
        fig.align_ylabels()
        fig.legend(handles=grid[0].lines, loc="outside upper center", ncol=2, frameon=False,
                   handlelength=2.4, handletextpad=.45, columnspacing=1.5, fontsize=7.6, labelspacing=.24)
        fig.savefig(destination / "cstr_recovery.pdf", bbox_inches="tight", pad_inches=.025,
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
