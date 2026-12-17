import numpy as np


from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.method import Method
from daelab.impl.base.problems.dae_problem import DAEProblem

from qmat import Q_GENERATORS, QDELTA_GENERATORS


class SDCMethod(Method):
    """
    SDC method class for general DAE problems.

    The method is the base class to design different SDC methods. For passed
    parameters ``num_nodes``, ``quad_type``, and ``node_type`` it generates
    the weights, nodes, and coefficient of spectral integration matrix ``Q``
    (representing the coefficients of a collocation method). The ``QD_type``
    indicates the choice of the ``QDelta`` matrix and refers to a certain
    SDC method. The ``initial_guess`` indicates how the
    provisional solution for the start is obtained. ``node_solver`` defines
    the solver used to solve the implicit system at each node. If it is not set,
    the default node solver (set by the problem) is used.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    QD_type : str
        Type of the method. The type refers to the choice of the ``QDelta``
        matrix leading to an SDC scheme.
    node_type : str
        Type of nodes. Default is ``"LEGENDRE".``
    node_solver : NodeSolver or None, optional
        Solver for the implicit systems at the nodes. If `None`, the
        problem's ``default_node_solver()`` is used.
    initial_guess : str, optional
        Type of how the provisional solution is computed to start the iterative
        SDC method. Default is ``"spread"``, i.e., the initial condition
        :math:`u0` is spread to each collocation node.

    Attributes
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    QD_type : str
        Type of the SDC method.
    node_type : str
        Type of nodes.
    right_is_node : bool
        Indicates whether the last collocation node is equal to the end
        of the time step.
    nodes : np.1darray
        Collocation nodes of quadrature rule ``"quad_type"``.
    weights : np.1darray
        Weights nodes of quadrature rule ``"quad_type"`` for collocation
        update.
    Q : np.ndarray
        Spectral integration matrix that contains quadrature weights of
        quadrature rule ``"quad_type"``.
    coll : Collocation
        Contains all information of the collocation type.
    u : NodeList
        List of states ``"u"``.
    f : NodeList
        List of evaluated right-hand sides of states ``"u"``.

    Notes
    -----
    ``init_node_values`` is the overall method to initialize the provisional
    solution at each node. It calls ``predict_node_value`` and
    ``init_node_rhs`` based on ``INITIAL_GUESSES``. Subclasses can overwrite
    ``predict_node_value``, ``init_node_rhs``, and ``INITIAL_GUESSES`` to
    extend the use of ``init_node_values``.
    """

    INITIAL_GUESSES = ("spread",)

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QD_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        initial_guess: str = "spread",
    ):
        if num_nodes < 2:
            raise ValueError("num_nodes must be greater than or equal to two!")

        if quad_type not in ["RADAU-RIGHT"]:
            raise ValueError(
                "Use 'RADAU-RIGHT'. Other quadrature types cannot be used yet."
            )

        if initial_guess not in self.INITIAL_GUESSES:
            raise ValueError(
                f"Unknown initial guess {initial_guess!r}; "
                f"choose one of {self.INITIAL_GUESSES}."
            )

        self.initial_guess = initial_guess

        self.num_nodes = num_nodes
        self.quad_type = quad_type
        self.node_type = node_type

        self.right_is_node = quad_type in ["RADAU-RIGHT"]

        self.nodes, self.weights, self.Q, self.coll = self._generate_coefficients()

        self.QD_type = QD_type
        self.QD = self.get_QDelta(QD_type=self.QD_type, k=1)

        self.__problem = None
        self._node_solver_arg = node_solver
        self._node_solver = node_solver

        self.u = None
        self.f = None

    @property
    def dtype_f(self):
        """
        Provides access to the problem-dependend datatype.

        Returns
        -------
        Array or PartitionedArray
            The problem datatype.
        """

        return self.problem.dtype_f

    @property
    def problem(self):
        """
        Provides access to the problem as private variable.

        Returns
        -------
        DAEProblem
            The problem instance.
        """

        if self.__problem is None:
            raise RuntimeError(
                f"{type(self).__name__} has no problem yet. "
                "Call setup(problem) or bind(problem) first."
            )
        return self.__problem

    @property
    def node_solver(self):
        """
        Solver for the implicit systems at the nodes.

        Returns
        -------
        NodeSolver
            The solver passed to the constructor or, if none was passed, the
            problem's ``default_node_solver()`` (created on first access).
        """

        if self._node_solver is None:
            self._node_solver = self.problem.default_node_solver()
        return self._node_solver

    def eval_f(self, u, t):
        """
        Wrapper method to evaluate the differential equation `f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of differential equation
            at current time.
        """

        return self.problem.f(u, t)

    def setup(self, problem: DAEProblem) -> None:
        """
        Sets the problem as attribute to the class.

        Parameters
        ----------
        problem : DAEProblem
            The problem instance.
        """
        self.__problem = problem
        self._node_solver = self._node_solver_arg
        self.setup_node_data()

    def setup_node_data(self):
        """Instantiates the datatypes for the method."""
        prob = self.problem

        self.u = NodeList(prob.dtype_u, prob.init, self.num_nodes)
        self.f = NodeList(self.dtype_f, prob.init, self.num_nodes)

    def _generate_coefficients(self):
        """
        Generate coefficients for SDC method.

        Returns
        -------
        nodes : np.1darray
            The collocation nodes.
        weights : np.1darray
            The corresponding weights for the collocation update.
        Q :  np.ndarray
            The spectral integration matrix.
        coll : qmat.qcoeff.collocation.Collocation
            The collocation generator.
        """

        coll = Q_GENERATORS["coll"](
            nNodes=self.num_nodes,
            nodeType=self.node_type,
            quadType=self.quad_type,
        )

        nodes, weights, Q = coll.genCoeffs()
        return nodes, weights, Q, coll

    def get_QDelta(self, QD_type, k: int = None):
        r"""
        Returns the :math:`Q_\Delta`-coefficients.

        Parameters
        ----------
        QD_type : str
            Type of :math:`Q_\Delta` matrix.
        k : int, optional
            Number of current sweep/iteration. It is only
            required for ``"MIN-SR-FLEX"``.

        Returns
        -------
        QDelta : np.ndarray
            The :math:`Q_\Delta` matrix.

        Raises
        ------
        ValueError
            If ``QDelta`` is not of lower-triangular form.
        """

        self.QD_generator = QDELTA_GENERATORS[QD_type](qGen=self.coll)
        QDelta = self.QD_generator.getQDelta(k=k)

        tri_upper = np.triu_indices_from(QDelta, k=1)
        if any(QDelta[tri_upper] != 0):
            raise ValueError("QDelta matrix must be of lower-triangular form!")

        return QDelta

    def update_variable_QDelta_coefficients(self, k: int = None):
        if self.QD_generator.isKDependent():
            self.QD = self.get_QDelta(self.QD_type, k=k)

    def init_node_values(self, t, dt):
        """
        Initializes the provisional solution at the nodes.

        For each node ``m``, the value ``u[m]`` is obtained from
        ``predict_node_value``, and the corresponding value of the
        right-hand side ``f[m]`` is set in ``init_node_rhs``.

        Parameters
        ----------
        t : float
            Initial time of the step.
        dt : float
            Time step size of the time step.
        """

        self._tau = [t + dt * node for node in self.nodes]
        tau = [t] + self._tau

        self.f[0] = self.eval_f(self.u[0], t)

        # Initialization of provisional solution by spreading it to each node
        for m in range(1, self.num_nodes + 1):
            self.u[m] = self.predict_node_value(tau, m)
            self.init_node_rhs(m, tau[m])

    def predict_node_value(self, tau, m):
        """
        Sets the value of ``u[m]`` specified by ``initial_guess``. For
        ``initial_guess = "spread"``, ``u[m]`` is set to the initial
        condition ``u[0]``.

        Parameters
        ----------
        tau : list
            List of collocation nodes.
        m : int
            Index.

        Returns
        -------
        Array or PartitionedArray
            The value at the certain node.
        """

        if self.initial_guess == "spread":
            return self.u[0]
        else:
            raise ValueError(
                f"{type(self).__name__} does not implement initial guess "
                f"{self.initial_guess!r}."
            )

    def init_node_rhs(self, m, t):
        """
        Stores what belongs to ``u[m]`` at time ``t``. The default is
        the evaluation of ``f``.

        Parameters
        ----------
        m : int
            Index in the list.
        t : float
            Time of the value.
        """

        self.f[m] = self.eval_f(self.u[m], t)

    def compute_defect(self):
        """Computes the defect term using `Q-Q_delta`."""
        raise NotImplementedError("Subclasses must implement compute_defect().")

    def update_node_values(self, t: float, dt: float, k: int):
        """Updates the node values."""
        raise NotImplementedError("Subclasses must implement update_node_values().")

    def compute_residual(self, dt: float):
        """Computes the residual."""

    def step_update(self):
        """Updates the step by computing the value at last node."""
        if self.right_is_node:
            u_step = self.u[-1].copy()
            return u_step

        raise ValueError(
            "Use 'RADAU-RIGHT'. Collocation updates cannot be performed yet."
        )
