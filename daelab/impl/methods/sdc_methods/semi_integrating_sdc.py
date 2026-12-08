from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC


class SemiIntegratingSDC(ConstrainedSDC):
    def init_node_values(self, t: float, dt: float):
        """
        Initializes the values at internal nodes. In `f`, the derivative of `u` is stored.
        """

        self.f[0][...] = 0.0

        # Initialization of provisional solution by spreading it to each node
        for m in range(1, self.num_nodes + 1):
            self.u[m] = self.u[0]
            self.f[m][...] = 0.0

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
                rhs.diff[:] += dt * self.QD[m, j] * self.f[j + 1].diff[:]

            q = dt * self.QD[m, m]
            u0 = prob.dtype_u(prob.init)
            u0[:] = (self.f[m].diff[:], self.u[m].alg[:])

            u_new = prob.solve_system_si(q, u0.copy(), tau[m], rhs)

            # Update of Y' and z
            self.f[m].diff[:] = u_new.diff.copy()
            self.u[m].alg[:] = u_new.alg.copy()

        # Update solution approximation
        integral = self.compute_integrate(dt)
        for m in range(self.num_nodes):
            self.u[m + 1].diff[:] = self.u[0].diff[:] + integral[m].diff[:]
