import numpy as np

from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.problems.dae_problem import DAEProblem

from qmat import QDELTA_GENERATORS


class IMEXSDCMethod(SDCMethod):
    """
    Base class for SDC methods with IMEX treatment.

    The method is the base class to design different SDC methods using an
    IMEX splitting. For passed parameters ``num_nodes``, ``quad_type``, and
    ``node_type`` it generates the weights, nodes, and coefficient of spectral
    integration matrix ``Q`` (representing the coefficients of a collocation
    method). While the ``QI_type`` indicates the choice of the ``QDelta_impl``
    matrix and represents the implicit part in a certain SDC method, the
    ``QE_type`` is the choice leading to ``QDelta_expl`` representing the
    explicit part of the SDC method. The ``initial_guess`` indicates how the
    provisional solution for the start is obtained. ``node_solver`` defines
    the solver used to solve the implicit system at each node. If it is not set,
    the default node solver (set by the problem) is used.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    QI_type : str
        The type refers to the choice of the ``QDelta_impl`` matrix leading to
        the implicit part of the SDC scheme.
    QE_type : str
        The type refers to the choice of the ``QDelta_expl`` matrix leading to
        the explicit part of the SDC scheme.
    node_type : str
        Type of nodes. Default is ``"LEGENDRE".``
    node_solver : NodeSolver or None, optional
        Solver for the node systems. If `None`, the problem's
        ``default_node_solver()`` is used.
    initial_guess : str, optional
        Type of how the provisional solution is computed to start the iterative
        SDC method. Default is ``"spread"``, i.e., the initial condition
        :math:`u0` is spread to each collocation node.

    Notes
    -----
    IMEX methods store the right-hand side with separated implicit and
    explicit part, i.e., as ``problem.dtype_f_imex`` evaluated by
    ``problem.f_imex``.
    """

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        initial_guess: str = "spread",
    ):
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            node_type=node_type,
            node_solver=node_solver,
            initial_guess=initial_guess,
        )

    @property
    def dtype_f(self):
        """
        Provides access to the problem-dependend datatype for imex treatment.

        Returns
        -------
        IMEXArray or SemiexplicitIMEXArray
            The problem datatype.
        """
        return self.problem.dtype_f_imex

    def eval_f(self, u, t):
        """
        Wrapper method to evaluate the differential equation `f(u, t)` using
        an imex splitting.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        IMEXArray
            Evaluated right-hand side of differential equation
            at current time.
        """
        return self.problem.f_imex(u, t)

    def bind(self, problem: DAEProblem):
        """
        Creates a copy of the instantiated method, and sets up ``problem``,
        see also ``Method.bind(self, problem)``. It is checked whether the
        problem supports an IMEX splitting by retrieving the ``supports_imex``
        variable.

        Parameters
        ----------
        problem : DAEProblem
            Problem the returned method is set up for.

        Returns
        -------
        bound : Method
            New object of the same type as ``self`` with ``problem`` set and the
            problem-dependent data created.

        Raises
        ------
        TypeError
            If the problem does not support an IMEX splitting.
        """
        if not problem.supports_imex:
            raise TypeError(
                f"{type(self).__name__} requires an IMEX splitting, but "
                f"{type(problem).__name__} does not provide one. "
                "Derive the problem from IMEXSplitting."
            )
        return super().bind(problem)

    def get_QDelta_implicit(self, QI_type, k_sweep: int = None):
        r"""
        Returns the :math:`Q^I_\Delta`-coefficients.

        Parameters
        ----------
        QI_type : str
            Type of :math:`Q_\Delta` matrix for the implicit part of the scheme.
        k_sweep : int, optional
            Number of current sweep/iteration. It is only
            required for ``"MIN-SR-FLEX"``.

        Returns
        -------
        QDelta_impl : np.ndarray
            The :math:`Q^I_\Delta` matrix.

        Raises
        ------
        ValueError
            If ``QDelta_impl`` is not of lower-triangular form.
        """
        QDelta_impl = QDELTA_GENERATORS[QI_type](
            qGen=self.coll,
        ).getQDelta(k=k_sweep)

        tri_upper = np.triu_indices_from(QDelta_impl, k=1)
        if np.any(QDelta_impl[tri_upper] != 0):
            raise ValueError("Implicit QDelta matrix must be of lower-triangular form!")

        return QDelta_impl

    def get_QDelta_explicit(self, QE_type, k_sweep: int = None):
        r"""
        Returns the :math:`Q^E_\Delta`-coefficients.

        Parameters
        ----------
        QI_type : str
            Type of :math:`Q_\Delta` matrix for the explicit part of the scheme.
        k_sweep : int, optional
            Number of current sweep/iteration. It is only
            required for ``"MIN-SR-FLEX"``.

        Returns
        -------
        QDelta_impl : np.ndarray
            The :math:`Q^E_\Delta` matrix.

        Raises
        ------
        ValueError
            If ``QDelta_expl`` is not of lower-triangular form or diagonal
            entries are nonzero.
        """
        QDelta_expl = QDELTA_GENERATORS[QE_type](
            qGen=self.coll,
        ).getQDelta(k=k_sweep)

        tri_upper = np.triu_indices_from(QDelta_expl, k=1)
        if any(QDelta_expl[tri_upper] != 0):
            raise ValueError("Explicit QDelta matrix must be of lower-triangular form!")

        diag = QDelta_expl.diagonal()
        if any(diag != 0.0):
            raise ValueError("Explicit QDelta matrix must have zero diagonal entries.")

        return QDelta_expl
