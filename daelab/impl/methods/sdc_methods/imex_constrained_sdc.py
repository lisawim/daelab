import numpy as np

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod


class IMEXConstrainedSDC(IMEXSDCMethod):
    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QI_type: str,
        QE_type: str,
        node_type: str = "LEGENDRE",
    ):
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            node_type=node_type,
        )

        self.QI_type = QI_type
        self.QE_type = QE_type

        self.QI = self.get_QDelta_implicit(QI_type=self.QI_type)
        self.QE = self.get_QDelta_explicit(QE_type=self.QE_type)

    def compute_defect(self, dt: float):
        """Computes the defect term using `Q-Q_delta`."""

        prob = self.problem

        defect = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            for j in range(self.num_nodes):
                defect[m].diff[:] += (
                    dt * (self.Q[m, j] - self.QI[m, j]) * self.f[j + 1].diff.impl[:]
                    + dt * (self.Q[m, j] - self.QE[m, j]) * self.f[j + 1].diff.expl[:]
                )

        return defect

    def update_node_values(self, t: float, dt: float):
        """Updates the node values."""

        prob = self.problem

        tau = [t + dt * node for node in self.nodes]

        defect = self.compute_defect(dt)
        for m in range(self.num_nodes):
            defect[m].diff[:] += self.u[0].diff[:]

        for m in range(self.num_nodes):
            rhs = defect[m].copy()
            for j in range(m):
                rhs.diff[:] += dt * (
                    self.QI[m, j] * self.f[j + 1].diff.impl[:]
                    + self.QE[m, j] * self.f[j + 1].diff.expl[:]
                )

            q = dt * self.QI[m, m]
            self.u[m + 1] = prob.solve_system_imex(q, self.u[m + 1], tau[m], rhs)

            self.f[m + 1] = self.eval_f(self.u[m + 1], tau[m])

    def compute_residual(self, dt):
        """Computes the residual."""
        prob = self.problem

        res_norm = []
        res = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            res[m].diff[:] += self.u[0].diff[:] - self.u[m + 1].diff[:]
            for j in range(self.num_nodes):
                res[m].diff[:] += dt * self.Q[m, j] * self.f[j + 1].diff.full_rhs[:]

            res_norm.append(np.max(np.abs(res[m].diff[:])))

        residual = max(res_norm)
        return residual
