import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from daelab.experiments.index_two_problems.order_linear_ascher_petzold import sync_ylim
from daelab.impl.base.problems.semi_explicit_dae_problem import _max_abs
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.methods.sdc_methods.imex_constrained_sdc import IMEXConstrainedSDC
from daelab.impl.methods.sdc_methods.semi_integrating_sdc import SemiIntegratingSDC
from daelab.impl.methods.sdc_methods.full_integrating_sdc import FullIntegratingSDC
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.simulation.time_stepper import TimeStepper
from daelab.impl.simulation.simulation import Simulation

from daelab.impl.base.statistics.statistic import statistic


@statistic("hidden_algebraic_constraint", when=("post_iteration", "post_step"))
def hidden_algebraic_constraint(state):
    g_h = state.problem.f_alg_hidden(state.u, state.time)
    return _max_abs(g_h)


QD_SELECTION = ("IE", "LU", "MIN-SR-S", "MIN-SR-NS", "MIN-SR-FLEX")

colors = ["lightgreen", "gold", "orange", "firebrick", "mediumorchid", "darkgrey"]
markers = ["o", "^", "h", "s", "d", "H", "*", "v", "D"]


problem = LinearAscherPetzoldDAE()
method_class = ConstrainedSDC

num_nodes = 3
maxiter = 10#2 * num_nodes - 1


t0, t_end = 0.0, 1.0
dt = 0.01

kwargs = {
    "num_nodes": num_nodes, "quad_type" :"RADAU-RIGHT", "QD_type": "IE", "initial_guess": "impl_euler"
}
u0 = problem.u_exact(t0)
meth = method_class(**kwargs)
meth.setup(problem)

meth.u[0] = u0
meth.init_node_values(t0, dt)
tau = [t0] + [t0 + dt * node for node in meth.nodes]
for m in range(len(meth.u)):
    print(problem.f_alg_hidden(meth.u[m], tau[m])[:])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for q, QD_type in enumerate(QD_SELECTION):
    if method_class.__name__ == "IMEXConstrainedSDC":
        kwargs = {
            "num_nodes": num_nodes,
            "quad_type" :"RADAU-RIGHT",
            "QD_type": QD_type,
            "QE_type": "EE",
        }
    else:
        kwargs = {
            "num_nodes": num_nodes, "quad_type" :"RADAU-RIGHT", "QD_type": QD_type
        }

    method = method_class(**kwargs)

    stepper = TimeStepper(problem, method, maxiter=maxiter, restol=-1)
    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t0 + dt, u0=u0, statistics=(hidden_algebraic_constraint,))

    u_end, stats = sim.run()

    g = stats.get("algebraic_constraint", step=0, event="post_iteration")
    g_h = stats.get("hidden_algebraic_constraint", step=0, event="post_iteration")

    style = {
        "color": colors[q],
        "marker": markers[q],
    }
    axs[0].semilogy(g.iteration, g.value, label=f"{QD_type}", **style)
    axs[1].semilogy(g_h.iteration, g_h.value, **style)

for ax in axs:
    ax.tick_params(axis="both", which="minor", bottom=False, left=False)

    ax.set_xlabel(r"iteration $k$")
    ax.set_xticks([k for k in range(1, maxiter + 1)])
    ax.set_xticklabels([k for k in range(1, maxiter + 1)])

    ax.set_xlim((0.8, maxiter + 0.2))

    ax.tick_params(axis="both", which="major", length=2.5, width=0.45)
    ax.tick_params(axis="both", which="minor", bottom=True, left=False, length=1.5, width=0.45)

    ax.grid(axis="both", which="major", linewidth=0.35, alpha=0.5)
    ax.grid(axis="both", which="minor", linewidth=0.2, alpha=0.15)

axs[0].set_ylabel(r"$||g(y^k_{M,t_1}, z^k_{M,t_1})||_\infty$")
axs[1].set_ylabel(r"$||g_y(y^k_{M,t_1})f(y^k_{M,t_1}, z^k_{M,t_1}) + g_t(y^k_{M,t_1})||_\infty$")

axs = sync_ylim(axs, min_y_set=1e-15)

handles, labels = axs[0].get_legend_handles_labels()

fig.legend(
    handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.00), ncol=maxiter + 1
)

plot_name = f"constraints_{method_class.__name__}_{num_nodes=}"
filename = "data" + "/" + "ASCHER-PETZOLD" + "/" + plot_name + ".png"
file_path = Path(filename)
file_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(filename, dpi=500, bbox_inches="tight")
plt.close(fig)
