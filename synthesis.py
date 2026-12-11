"""Generate and rigorously check certificate candidates for the published CSTR."""

import json
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.linalg import eigvalsh, solve_discrete_are

import model as m
from enclosures import exact_equilibrium, hulls, midpoint, vertices
from intervals import check_arithmetic_contract
from verification import (
    Q_c,
    component_covers,
    detectability_vertices,
    ellipsoid_support,
    mixed_vertices,
    point,
    terminal_matrices,
    terminal_policy_vertices,
    verify,
)

SOLVED = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


def gram(J, P):
    return J.swapaxes(-1, -2) @ P @ J


def peak(A, B):
    return float(eigvalsh(A, B).max())


def pad(bound):
    # Leave numerical slack for the independent interval residual check.
    return bound + 1e-8 * max(1.0, abs(bound))


def regularity(nominal, disturbed, solver):
    A = vertices(nominal[..., :2])
    B_w = vertices(disturbed[..., 3:4])
    corners = vertices(hulls(nominal[..., :2], 6)).reshape(-1, 2, 2)
    I = np.eye(2)
    G = cp.Variable((2, 2), symmetric=True)
    rate_squared = cp.Parameter(nonneg=True)
    margin = cp.Variable()
    constraints = [cp.trace(G) == 2, G >> 0.15 * I]
    constraints += [rate_squared * G - a.T @ G @ a >> margin * I for a in corners]
    problem = cp.Problem(cp.Maximize(margin), constraints)

    identity_rate = np.sqrt(peak(gram(A, I), I))
    low, high = 1.0, (np.ceil(1000 * identity_rate) + 1) / 1000 + 0.5
    best = None
    for _ in range(11):
        trial = (low + high) / 2
        rate_squared.value = trial**2
        problem.solve(solver=solver)
        if (problem.status in SOLVED and G.value is not None
                and margin.value is not None and margin.value > 0):
            high = trial
            best = (G.value + G.value.T) / 2
        else:
            low = trial
    if best is None:
        raise ValueError("No feasible regularity metric in the selected rate trials")
    G_z = np.round(best, 3)
    G_z *= 2 / np.trace(G_z)
    L_x = (np.ceil(1000 * np.sqrt(peak(gram(A, G_z), G_z))) + 1) / 1000
    L_w = (np.ceil(1e6 * np.sqrt(gram(B_w, G_z).max())) + 1) / 1e6
    return G_z, float(L_x), float(L_w)


def detectability(corners, G_z, eta, Q, R, solver):
    # Solve at trace two and scale the metric and supply by 16 together.
    scale = 16
    P = cp.Variable((2, 2), symmetric=True)
    alignment = cp.Variable()
    output = np.array([0.0, m.S[1] / m.output_scale])
    supply = cp.bmat([[eta * P + (R / scale) * np.outer(output, output), np.zeros((2, 1))],
                      [np.zeros((1, 2)), np.array([[Q / scale]])]])
    constraints = [cp.trace(P) == 2, P >> 0.1 * np.eye(2), P >> alignment * G_z]
    for J in corners:
        PJ = P @ J
        constraints.append(cp.bmat([[supply, PJ.T], [PJ, P]]) >> 1e-4 * np.eye(5))
    problem = cp.Problem(cp.Maximize(alignment), constraints)
    problem.solve(solver=solver)
    if problem.status not in SOLVED or P.value is None:
        raise ValueError(f"Estimator SDP ended with status {problem.status}")
    return scale * np.round((P.value + P.value.T) / 2, 3)


def terminal_lqr():
    A, B, _ = [block.full() for block in m.f.jacobian()(np.zeros(2), 0.0, 0.0, np.zeros(2))]
    X = solve_discrete_are(A, B, m.Q_c, np.array([[m.R_c]]))
    K_f = -np.linalg.solve(m.R_c + B.T @ X @ B, B.T @ X @ A)
    # Pull the MPC-coordinate cost and feedback back to z and physical coolant.
    T = m.S / m.D
    P_f_z = 1.25 * np.outer(T, T) * X
    return (P_f_z + P_f_z.T) / 2, (m.coolant_scale * K_f * T)[0]


def value_bounds(A_K, P_f, Q_k, solver):
    Q_v, upper = {}, {}
    stage, metric = midpoint(Q_k), midpoint(Q_c)
    measure = metric / np.max(np.abs(metric))
    previous = P_f
    for N in (1, 2):
        # Scale the cost recursion for conditioning, then add a strict margin.
        scale = np.max(np.abs(previous))
        old = previous / scale
        V = cp.Variable((2, 2), symmetric=True)
        level = cp.Variable()
        slack = 1e-7 * np.eye(2)
        constraints = [V << level * measure, V << old - slack]
        for cost in (stage / scale + gram(A_K, old)).reshape(-1, 2, 2):
            constraints.append(V - cost >> slack)
        problem = cp.Problem(cp.Minimize(level + 0.001 * cp.trace(V)), constraints)
        problem.solve(solver=solver)
        if problem.status not in SOLVED or V.value is None:
            raise ValueError(f"Terminal-policy SDP for N={N} ended with status {problem.status}")
        previous = scale * ((V.value + V.value.T) / 2 + 3e-8 * np.eye(2))
        Q_v[str(N)] = previous.tolist()
        upper[str(N)] = pad(peak(previous, metric))
    return Q_v, upper


def synthesize(solver):
    check_arithmetic_contract()
    reference = m.certificate
    proof = reference["proof"]
    equilibrium_box = reference["equilibrium_isolating_box"]
    root, _, _ = exact_equilibrium(equilibrium_box)
    nominal, disturbed = component_covers(proof["component_grid"])
    G, L_x, L_w = regularity(nominal, disturbed, solver)
    J = detectability_vertices(disturbed, proof["detectability_hulls"])
    P = detectability(J, G, m.eta, m.Q, m.R, solver)
    P_f, K_f = terminal_lqr()
    K = point([K_f])
    inverse, Q_k = terminal_matrices(point(P_f), K)
    A_K = terminal_policy_vertices(root, inverse, K, proof)
    Q_v, upper = value_bounds(A_K, P_f, Q_k, solver)

    r = proof["regularity_radius"]
    extent = (r * ellipsoid_support(inverse, point(np.diag(m.S)))).hi
    A, B_w = mixed_vertices(root, extent, proof["mixed_grid"])
    state = gram(A, P_f)
    return {
        "equilibrium_isolating_box": equilibrium_box,
        "G_z": G.tolist(), "P_z": P.tolist(), "P_f_z": P_f.tolist(), "K_f_z": K_f.tolist(),
        "c_f": m.c_f, "Q": m.Q, "R": m.R, "eta": m.eta, "Q_v_z": Q_v,
        "bounds": {
            "L_x": L_x, "L_w_per_L_min": L_w, "Q_v_over_Q_c": upper,
            "L_e": pad(np.sqrt(peak(state, P))), "L_s": pad(np.sqrt(peak(state, P_f))),
            "L_d_per_L_min": pad(np.sqrt(gram(B_w, P_f).max())),
            "H_over_P": pad(peak(P_f, P)),
        },
        "proof": proof,
        "reachability": {key: reference["reachability"][key]
                         for key in ("one_step_coolant_cells", "two_step_coolant_K")},
    }


def main():
    solver = cp.CLARABEL
    print(f"SDP solver {solver}", flush=True)
    certificate = synthesize(solver)
    for name in ("G_z", "P_z", "P_f_z", "K_f_z"):
        print(f"{name} = {certificate[name]}")
    for horizon, matrix in certificate["Q_v_z"].items():
        print(f"Q_v_z({horizon}) = {matrix}")
    path = Path(__file__).with_name("data") / "synthesized.json"
    path.write_text(json.dumps(certificate, indent=2, allow_nan=False) + "\n")
    print(f"Candidate written to {path.relative_to(Path(__file__).parent)}")
    small_gain, _ = verify(certificate)
    if not small_gain:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
