"""Full-space MHE and MPC for the three output-feedback schemes."""

import casadi as ca
import numpy as np

import model as m


x_min, x_max = m.normalized_state(m.state_bounds)
u_min, u_max = m.normalized_coolant(np.array(m.coolant_bounds))
d_min, d_max = np.array(m.flow_bounds) / m.flow_scale
feasibility_tol = 1e-7
ipopt_options = {
    "ipopt.tol": 1e-8,
    "ipopt.constr_viol_tol": feasibility_tol,
    "ipopt.max_iter": 500,
    "ipopt.acceptable_iter": 0,
    "ipopt.nlp_scaling_method": "none",
    "ipopt.bound_relax_factor": 0.0,
    "ipopt.linear_solver": "mumps",
    "ipopt.print_level": 0,
    "ipopt.sb": "yes",
    "print_time": False,
    "error_on_fail": False,
}


def estimation_block(X_hat, d_hat, prior, u_past, y_past):
    M = d_hat.numel()
    error = X_hat[:, 0] - prior
    J_e = m.eta**M * (error.T @ m.P @ error)
    dynamics = []
    for i in range(M):
        # Node i is t-M+i. The last measurement informs node M-1.
        v_hat = y_past[i] - m.h(X_hat[:, i], u_past[i])
        J_e += m.eta**(M - i - 1) * (m.Q * d_hat[i]**2 + m.R * v_hat**2)
        dynamics.append(X_hat[:, i + 1] - m.f(X_hat[:, i], u_past[i], d_hat[i]))
    return J_e, dynamics


def control_block(X_bar, U_bar):
    terminal = X_bar[:, -1]
    V_f = terminal.T @ m.P_f @ terminal
    J_c = V_f
    dynamics = []
    for i in range(U_bar.numel()):
        x, u = X_bar[:, i], U_bar[i]
        J_c += x.T @ m.Q_c @ x + m.R_c * u**2
        dynamics.append(X_bar[:, i + 1] - m.f(x, u, 0.0))
    return J_c, V_f, dynamics


def rollout(initial, inputs):
    states = [initial]
    for u in inputs:
        states.append(np.asarray(m.f(states[-1], u, 0.0)).ravel())
    return np.array(states)


def box_violation(values, lower, upper):
    return float(max(0.0, np.max(lower - values), np.max(values - upper)))


def replay(paths, prior, u_past, y_past, x_initial, form):
    """Evaluate the original objectives and constraints at the returned nodes."""
    J_e = J_c = J_s = V_f = 0.0
    violations = {}
    if "X_hat" in paths:
        X_hat, d_hat = paths["X_hat"], paths["d_hat"]
        error = X_hat[0] - prior
        v_hat = y_past - np.array([float(m.h(x, u)) for x, u in zip(X_hat[:-1], u_past, strict=True)])
        discounts = m.eta**np.arange(len(d_hat) - 1, -1, -1)
        J_e = m.eta**len(d_hat) * (error @ m.P @ error)
        J_e += discounts @ (m.Q * d_hat**2 + m.R * v_hat**2)
        successors = [np.asarray(m.f(x, u, d)).ravel()
                      for x, u, d in zip(X_hat[:-1], u_past, d_hat, strict=True)]
        violations.update(estimation_dynamics=float(np.max(np.abs(X_hat[1:] - successors))),
                          estimation_state=box_violation(X_hat, x_min, x_max),
                          disturbance=box_violation(d_hat, d_min, d_max))
    if "X_bar" in paths:
        X_bar, U_bar = paths["X_bar"], paths["U_bar"]
        V_f = X_bar[-1] @ m.P_f @ X_bar[-1]
        J_c = np.einsum("ni,ij,nj->", X_bar[:-1], m.Q_c, X_bar[:-1])
        J_c += m.R_c * (U_bar @ U_bar) + V_f
        successors = [np.asarray(m.f(x, u, 0.0)).ravel()
                      for x, u in zip(X_bar[:-1], U_bar, strict=True)]
        violations.update(control_dynamics=float(np.max(np.abs(X_bar[1:] - successors))),
                          control_state=box_violation(X_bar, x_min, x_max),
                          input=box_violation(U_bar, u_min, u_max),
                          terminal=float(max(0.0, V_f - m.c_f)))
        if form == "mpc":
            violations["initial_state"] = float(np.max(np.abs(X_bar[0] - x_initial)))
        if form == "hard":
            violations["hard_coupling"] = float(np.max(np.abs(X_hat[-1] - X_bar[0])))
        if form == "soft":
            mismatch = X_hat[-1] - X_bar[0]
            J_s = m.lambda_s * (mismatch @ m.P_s @ mismatch)
    return J_e, J_c, J_s, V_f, violations


class ShootingProblem:
    """A fixed-size NLP for standalone MHE, standalone MPC, hard or soft coupling."""

    def __init__(self, form, M=m.M, N=m.N):
        if form not in ("mhe", "mpc", "hard", "soft"):
            raise ValueError(f"Unknown optimization problem {form!r}")
        if any(type(h) is not int or h < 1 for h in (M, N)):
            raise ValueError("Both horizons must be positive integers")
        self.form, self.M, self.N = form, M, N
        self.has_estimation, self.has_control = form != "mpc", form != "mhe"
        variables, parameters, equalities = [], [], []
        lower, upper = [], []
        J_e = J_c = J_s = 0.0
        if self.has_estimation:
            X_hat = ca.MX.sym("X_hat", 2, M + 1)
            d_hat = ca.MX.sym("d_hat", M)
            prior = ca.MX.sym("prior", 2)
            u_past, y_past = ca.MX.sym("u_past", M), ca.MX.sym("y_past", M)
            J_e, dynamics = estimation_block(X_hat, d_hat, prior, u_past, y_past)
            variables += [ca.vec(X_hat), d_hat]
            parameters += [prior, u_past, y_past]
            equalities += dynamics
            lower += [np.tile(x_min, M + 1), np.full(M, d_min)]
            upper += [np.tile(x_max, M + 1), np.full(M, d_max)]

        if self.has_control:
            X_bar, U_bar = ca.MX.sym("X_bar", 2, N + 1), ca.MX.sym("U_bar", N)
            J_c, V_f, dynamics = control_block(X_bar, U_bar)
            variables += [ca.vec(X_bar), U_bar]
            lower += [np.tile(x_min, N + 1), np.full(N, u_min)]
            upper += [np.tile(x_max, N + 1), np.full(N, u_max)]
            if form == "mpc":
                x_initial = ca.MX.sym("x_initial", 2)
                parameters.append(x_initial)
                equalities.append(X_bar[:, 0] - x_initial)
            elif form == "hard":
                equalities.append(X_bar[:, 0] - X_hat[:, -1])
            elif form == "soft":
                mismatch = X_hat[:, -1] - X_bar[:, 0]
                J_s = m.lambda_s * (mismatch.T @ m.P_s @ mismatch)
            equalities += dynamics

        objective = J_e + J_c
        if form in ("hard", "soft"):
            # A positive multiplier preserves the minimizers of the joint cost.
            objective = (m.lambda_e * J_e + J_c + J_s) / np.sqrt(m.lambda_e)
        z, p, g = ca.vertcat(*variables), ca.vertcat(*parameters), ca.vertcat(*equalities)
        n_eq = g.numel()
        self.dimensions = z.numel(), n_eq, int(self.has_control)
        lbg, ubg = [0.0] * n_eq, [0.0] * n_eq
        if self.has_control:
            g = ca.vertcat(g, V_f)
            lbg.append(-np.inf)
            ubg.append(m.c_f)
        self.bounds = dict(lbx=np.concatenate(lower), ubx=np.concatenate(upper), lbg=lbg, ubg=ubg)
        self.costs = ca.Function(f"{form}_costs", [z, p], [ca.vertcat(J_e, J_c, J_s)])
        self.solver = ca.nlpsol(f"{form}_solver", "ipopt", dict(x=z, p=p, f=objective, g=g), ipopt_options)

    def guess(self, prior, u_past, x_initial, previous):
        parts = []
        if self.has_estimation:
            if previous is None:
                start = prior if np.all((x_min <= prior) & (prior <= x_max)) else np.zeros(2)
                X_hat, d_hat = rollout(start, u_past), np.zeros(self.M)
            else:
                old = previous["X_hat"]
                last = m.f(old[-1], u_past[-1], 0.0)
                X_hat = np.vstack((old[1:], np.asarray(last).ravel()))
                d_hat = np.r_[previous["d_hat"][1:], 0.0]
            parts += [X_hat.ravel(), d_hat]

        if self.has_control:
            U_bar = np.zeros(self.N)
            if previous is not None:
                old = previous["X_bar"]
                U_bar = np.r_[previous["U_bar"][1:], m.K_f @ old[-1]]
            if self.form == "soft" and previous is not None:
                last = m.f(old[-1], U_bar[-1], 0.0)
                X_bar = np.vstack((old[1:], np.asarray(last).ravel()))
            else:
                if self.form == "mpc":
                    start = x_initial
                elif self.form == "hard":
                    start = X_hat[-1]
                else:
                    start = np.zeros(2)
                X_bar = rollout(start, U_bar)
            parts += [X_bar.ravel(), U_bar]
        return np.concatenate(parts)

    def unpack(self, z):
        paths = {}
        if self.has_estimation:
            n = 2 * (self.M + 1)
            X_hat = z[:n].reshape(-1, 2)
            paths.update(X_hat=X_hat, x_hat=X_hat[-1], d_hat=z[n:n + self.M])
            z = z[n + self.M:]
        if self.has_control:
            n = 2 * (self.N + 1)
            paths.update(X_bar=z[:n].reshape(-1, 2), U_bar=z[n:], u=float(z[n]))
        return paths

    def solve(self, prior=None, u_past=None, y_past=None, *, x_initial=None, previous=None):
        """Solve with normalized data and an optional accepted preceding window."""
        if self.has_estimation:
            prior, u_past, y_past = (np.asarray(a, dtype=float) for a in (prior, u_past, y_past))
            if (prior.shape != (2,) or u_past.shape != (self.M,) or y_past.shape != (self.M,)
                    or not all(np.all(np.isfinite(a)) for a in (prior, u_past, y_past))
                    or box_violation(u_past, u_min, u_max) > feasibility_tol):
                raise ValueError("Expected a complete, admissible estimation window through t-1")
            p = np.concatenate((prior, u_past, y_past))
        else:
            x_initial = np.asarray(x_initial, dtype=float)
            if x_initial.shape != (2,) or not np.all(np.isfinite(x_initial)):
                raise ValueError("Expected a finite nominal initial state")
            p = x_initial

        statuses = []
        # A rejected shifted guess gets one cold retry. The first window starts cold.
        starts = (previous, None) if previous is not None and previous["success"] else (None,)
        for start in starts:
            violations = {}
            guess = self.guess(prior, u_past, x_initial, start)
            try:
                solution = self.solver(p=p, x0=guess, **self.bounds)
            except RuntimeError as error:
                statuses.append(str(error))
                continue
            stats = self.solver.stats()
            statuses.append(stats["return_status"])
            z = np.asarray(solution["x"]).ravel()
            if not np.all(np.isfinite(z)) or not np.isfinite(float(solution["f"])):
                continue
            paths = self.unpack(z)
            J_e, J_c, J_s, V_f, violations = replay(paths, prior, u_past, y_past, x_initial, self.form)
            symbolic = np.asarray(self.costs(z, p)).ravel()
            if (stats["success"]
                    and np.all(np.isfinite(symbolic))
                    and all(np.isfinite(r) and r <= feasibility_tol for r in violations.values())
                    and np.allclose(symbolic, [J_e, J_c, J_s], atol=1e-10, rtol=1e-9)):
                costs = {"J_e": float(J_e)} if self.has_estimation else {}
                if self.has_control:
                    costs.update(J_c=float(J_c), J_s=float(J_s), V_f=float(V_f))
                return dict(paths, **costs, success=True, status={self.form: tuple(statuses)},
                            violations=violations)
        return dict(success=False, status={self.form: tuple(statuses)}, violations=violations)


def controller(scheme, M=m.M, N=m.N):
    """Build once and return a solve function for successive estimation windows."""
    if scheme in ("hard", "soft"):
        return ShootingProblem(scheme, M, N).solve
    if scheme != "sequential":
        raise ValueError(f"Unknown output-feedback scheme {scheme!r}")
    mhe = ShootingProblem("mhe", M, N)
    mpc = ShootingProblem("mpc", M, N)

    def solve(prior, u_past, y_past, *, previous=None):
        estimate = mhe.solve(prior, u_past, y_past, previous=previous)
        if not estimate["success"]:
            return estimate
        control = mpc.solve(x_initial=estimate["x_hat"], previous=previous)
        # Keep a successful estimate even if MPC returns no accepted command.
        return {**estimate, **control, "status": estimate["status"] | control["status"],
                "violations": estimate["violations"] | control["violations"]}

    return solve
