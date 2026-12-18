import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.simulation.time_stepper import TimeStepper
from daelab.impl.simulation.simulation import Simulation


QD_SELECTION = ["IE", "EE", "LU", "MIN-SR-NS", "MIN-SR-S", "MIN-SR-FLEX"]


colors = ["yellow", "gold", "orange", "red", "pink", "mediumpurple"]
linestyles = ["solid", "dotted"]
markers = ["o", "^", "h", "s", "d", "H", "*", "v", "D"]
offsets = [0.7, 0.45, 0.6, 0.55, 0.55, 0.5, 0.45]


def compute_constant_reference_order(dt_list, err_iter, k):
    """Computes constants to shift reference order lines in plot."""

    dt_ref = dt_list[0]
    err_ref = err_iter[0]

    C = err_ref / dt_ref ** (k + 1)
    return C


def sync_ylim(axs, min_y_set=1e-15):
    """
    Synchronize y-axis limits across all subplots by finding the global min/max.
    """

    min_y, max_y = None, None

    # Find global min/max y-limits across all axes
    for ax in axs:
        y_limits = ax.get_ylim()

        # Ignore non-positive values for log scale
        if ax.get_yscale() == "log":
            y_limits = [y for y in y_limits if y > 0]
            if not y_limits:
                continue

        if min_y is None or y_limits[0] < min_y:
            min_y = y_limits[0]
        if max_y is None or y_limits[1] > max_y:
            max_y = y_limits[1]

    # Apply the same limits to all subplots
    for ax in axs:
        if ax.get_yscale() == "log":
            if min_y is not None and min_y <= 0:
                min_y = min_y_set
            ax.set_ylim(min_y, max_y)
        else:
            ax.set_ylim(min_y, max_y)

    return axs


t0, t_end = 0.0, 1.0
n_steps_list = [20, 50, 100, 200, 500, 1000, 2000, 5000]
dts = np.asarray([t_end / n_steps for n_steps in n_steps_list])
dts_short = dts[1:5]

problem = LinearManufacturedDAE()

u0 = problem.u_exact(t0)

num_nodes = 3
maxiter = 2 * num_nodes - 1
for QD_type in QD_SELECTION:
    method = ConstrainedSDC(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type)

    stepper = TimeStepper(problem, method, maxiter=maxiter, restol=-1)

    diff, alg = [], []
    for dt in dts:
        sim = Simulation(stepper, t0=t0, dt=dt, t_end=t0 + dt, u0=u0)

        u_ex = problem.u_exact(t0 + dt)
        e_diff_pre = np.array([np.max(np.abs(u_ex.diff.values - u0.diff.values))])
        e_alg_pre = np.array([np.max(np.abs(u_ex.alg.values - u0.alg.values))])

        u_end, stats = sim.run()

        e_diff_post = stats.get("e_global_diff", step=0, event="post_iteration").value
        e_alg_post = stats.get("e_global_alg", step=0, event="post_iteration").value

        e_diff = np.concatenate((e_diff_pre, e_diff_post))
        e_alg = np.concatenate((e_alg_pre, e_alg_post))

        diff.append(e_diff), alg.append(e_alg)

    # Shape (n_dt, n_iter): Zeile = Schrittweite, Spalte = Iteration k
    diff = np.vstack(diff)
    alg = np.vstack(alg)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for k in range(diff.shape[1]):
        style = {
            "color": colors[k % len(colors)],
            "marker": markers[k % len(markers)],
            "linestyle": linestyles[k % 2],
        }
        axs[0].loglog(dts, diff[:, k], label=f"k = {k}", **style)
        axs[1].loglog(dts, alg[:, k], **style)

        for ax, err in zip(axs, (diff[:, k], alg[:, k]), strict=False):
            C = compute_constant_reference_order(dts, err, k)
            ref = C * dts_short ** (k + 1)
            ax.loglog(
                dts_short,
                ref,
                color="black",
                linewidth=1.0,
                linestyle="dashed",
            )
            ax.text(
                dts_short[-1] * 0.8,
                ref[-1] * offsets[k % len(offsets)],
                rf"${k + 1}$",
                fontsize=7,
                va="center",
                ha="left",
                color="black",
            )

    for ax in axs:
        ax.tick_params(axis="both", which="minor", bottom=False, left=False)

        ax.set_xlabel(r"time step size $\Delta t$")

        ax.grid(linewidth=0.5)

    axs[0].set_ylabel(r"LTE $||y(t_1) - y^k_{M,t_1}||_{\infty}$")
    axs[1].set_ylabel(r"LTE $||z(t_1) - z^k_{M,t_1}||_{\infty}$")

    axs = sync_ylim(axs, min_y_set=1e-15)

    handles, labels = axs[0].get_legend_handles_labels()

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.00), ncol=maxiter + 1
    )

    plot_name = f"order_iteration_linear_{num_nodes=}_{QD_type}"
    filename = "data" + "/" + "LINEAR-MANUFACTURED" + "/" + plot_name + ".png"
    file_path = Path(filename)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(filename, dpi=500, bbox_inches="tight")
    plt.close(fig)
