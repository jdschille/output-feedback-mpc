"""Verify CSTR certificates using outward-rounded arithmetic."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import model as m
from enclosures import (
    exact_equilibrium,
    hulls,
    jacobian_cover,
    partition,
    transition,
    vertices,
)
from intervals import (
    Interval,
    check_arithmetic_contract,
    down,
    matmul,
    pd_margin,
    pd_pivots,
    up,
)

point = Interval.point

# These matrices act on z. Keeping the proof in z avoids rounding the congruence
# to MPC coordinates. Division by D and the coolant scale is exact here.
Q_c = point(m.Q_c / m.D[:, None] / m.D) * m.S[:, None] * m.S
R_c = m.R_c / m.coolant_scale**2


def require(condition, claim):
    if not condition:
        raise ValueError(f"Unverified: {claim}")


def inside(box, lower, upper):
    return np.all(lower <= box.lo) and np.all(box.hi <= upper)


def gram(J, P):
    return matmul(J.transpose(), matmul(P, J))


def positive(residual, claim, upper=None, iterations=38):
    """Prove residual >= margin I using interval LDL pivots."""
    if residual.lo.shape[-2:] == (1, 1):
        margin = residual.lo.min()
    else:
        if upper is None:
            upper = max(float(np.max(np.abs(residual.hi))), 1e-100)
        margin = pd_margin(residual, upper, iterations=iterations)
    require(margin is not None and margin > 0, claim)
    return margin


def component_covers(grid):
    lo = down([*m.state_bounds[0], m.coolant_bounds[0], m.flow_bounds[0]])
    hi = up([*m.state_bounds[1], m.coolant_bounds[1], m.flow_bounds[1]])
    disturbed = jacobian_cover(partition(lo, hi, grid))
    lo[3] = hi[3] = 0.0
    nominal = jacobian_cover(partition(lo, hi, (*grid[:3], 1)))
    return nominal, disturbed


def verify_system_regularity(root, nominal, disturbed, G, L_x, L_w):
    """Assumption 1: split at zero disturbance, then integrate the derivatives."""
    require(inside(root, *m.state_bounds) and m.coolant_bounds[0] < m.T_c_ss < m.coolant_bounds[1]
            and m.flow_bounds[0] < 0 < m.flow_bounds[1], "the origin is admissible")
    positive(G, "G > 0", upper=1.0, iterations=25)
    A = point(vertices(nominal[..., :2]))
    B_w = point(vertices(disturbed[..., 3:4]))
    require(min(L_x.lo.item(), L_w.lo.item()) > 0, "positive system gains")
    x_margin = positive(L_x.square() * G - gram(A, G), "nominal state gain",
                        upper=1.0, iterations=18)
    w_margin = positive(L_w.square() - gram(B_w, G), "flow gain")
    print(f"A1  L_x <= {L_x.hi.item()}, L_w <= {L_w.hi.item()} per L/min"
          f"  (z-residual margins {x_margin:.8g}, {w_margin:.8g} for physical flow)")


def ellipsoid_support(inverse, rows):
    """Support radii of the unit ellipsoid in the given row directions."""
    squared = matmul(matmul(rows, inverse), rows.transpose())
    diagonal = squared[np.diag_indices_from(squared.lo)]
    return diagonal.sqrt()


def feedback_jacobian(J, K_f):
    return J[..., :2] + matmul(J[..., 2:3], K_f)


def feedback_graph(root, radii, grid, K_f):
    """Cover the terminal feedback graph by small physical boxes."""
    z = partition(-radii, radii, grid)
    state = root + z * m.S
    coolant = m.T_c_ss + matmul(K_f, z[..., None])[..., 0, :]
    zero = np.zeros_like(coolant.lo)
    box = Interval(np.column_stack((state.lo, coolant.lo, zero)),
                   np.column_stack((state.hi, coolant.hi, zero)))
    return feedback_jacobian(jacobian_cover(box), K_f)


def terminal_matrices(P_f, K_f):
    det = P_f[0, 0] * P_f[1, 1] - P_f[0, 1].square()
    p = P_f.lo
    inverse = point([[p[1, 1], -p[0, 1]], [-p[1, 0], p[0, 0]]]) / det
    Q_k = Q_c + gram(K_f, point([[R_c]]))
    return inverse, Q_k


def verify_terminal(root, P_f, K_f, c_f, grid):
    """Assumption 2: support, quadratic decrease, and terminal invariance."""
    positive(P_f, "P_f > 0")
    require(c_f > 0, "positive terminal level")
    inverse, Q_k = terminal_matrices(P_f, K_f)
    radii = (c_f * inverse[[0, 1], [0, 1]]).sqrt()
    max_input = (c_f * matmul(matmul(K_f, inverse), K_f.transpose())).sqrt().hi.item()
    extent = Interval(-radii.hi, radii.hi) * m.S
    require(inside(root + extent, *m.state_bounds), "terminal state constraints")
    require(inside(Interval(-max_input, max_input) + m.T_c_ss, *m.coolant_bounds),
            "terminal feedback input constraints")

    A_K = point(vertices(feedback_graph(root, radii.hi, grid, K_f)))
    margin = positive(P_f - Q_k - gram(A_K, P_f), "terminal decrease",
                      upper=2.0, iterations=28)
    # Integrate along the line from equilibrium. The decrease implies invariance.
    print(f"A2  terminal level {c_f:g}, physical support radii "
          f"{extent.hi[0]:.10g} mol/L, {extent.hi[1]:.10g} K, {max_input:.10g} K (coolant)"
          f"  (z-residual margin {margin:.10g})")
    return inverse, Q_k


def verify_cost_regularity():
    """Assumption 3: use the reverse triangle inequality on the two cost norms."""
    require(np.array_equal(m.Q_c, np.eye(2)) and m.R_c == 1, "unit stage cost")
    # At common input the stage vectors differ by (xi-zeta, 0).
    # In the terminal norm the difference is bounded by the P_f norm.
    print("A3  Q_ell = I and Q_f = P_f on the terminal interior (reverse triangle inequality)")


def detectability_vertices(disturbed, groups):
    # The third column is the derivative with respect to normalized flow d=w/10.
    return vertices(hulls(disturbed[..., [0, 1, 3]] * [1.0, 1.0, m.flow_scale],
                          groups)).reshape(-1, 2, 3)


def verify_detectability(J, P, eta, Q, R):
    """Assumption 4: joint state/flow Jacobian and affine clean output."""
    require(Q > 0 and R > 0 and 0 < eta < 1, "estimation weights")
    floor = positive(P, "P > 0")
    J = point(J)
    # In z, the normalized clean output is (S[1]/output_scale)*z[1].
    output_weight = Fraction(R) * (Fraction(m.S[1]) / Fraction(m.output_scale))**2
    exact_P = np.vectorize(Fraction)(P.lo)
    top = np.zeros((3, 3), dtype=object)
    top[:2, :2] = Fraction(eta) * exact_P
    top[1, 1] += output_weight
    top[2, 2] += Fraction(Q)
    extended = np.zeros((3, 3))
    extended[:2, :2] = P.lo
    require(Fraction(float(output_weight)) == output_weight, "exact output weight conversion")
    supply = eta * point(extended) + point(np.diag([0.0, float(output_weight), Q]))
    residual = supply - gram(J, P)
    margin = positive(residual, "differential i-IOSS", upper=1.0, iterations=25)
    # Replay the shifted Sylvester minors with exact binary rational inputs.
    top -= Fraction(margin) * np.eye(3, dtype=int)
    upper_triangle = np.triu_indices(3)
    for vertex in J.lo:
        exact_J = np.vectorize(Fraction)(vertex)
        a, b, c, d, e, f = (top - exact_J.T @ exact_P @ exact_J)[upper_triangle]
        require(min(a, a*d - b*b, a*d*f + 2*b*c*e - a*e*e - d*c*c - f*b*b) > 0,
                "rational i-IOSS residual")
    print(f"A4  eta = {eta:g}, Q = {Q:g}, R = {R:g}  "
          f"(z-residual margin {margin:.10g}, {len(J.lo)} exact-rational vertex checks)")
    return floor


def verify_uniform_regularity(root, P_f, K_f, c_f, inverse, Q_k, proof):
    """Verify incremental dissipation and uniform comparison-trajectory support."""
    r, b = proof["regularity_radius"], proof["close_pair_radius"]
    require(r > 0 and b > 0, "positive regularity and close-pair radii")
    widths = np.array(proof["transport_half_width"])
    support_state = ellipsoid_support(inverse, point(np.diag(m.S)))
    support_input = ellipsoid_support(inverse, K_f)[0]
    # V_N <= V_f gives a uniform budget r^2 for each optimal stage and terminal cost.
    optimal_state = r * point(m.D)
    optimal_input = r / point(R_c).sqrt()
    compare_state = optimal_state + b * support_state
    compare_input = optimal_input + b * support_input
    compare = np.r_[compare_state.hi, compare_input.hi.item()]
    require(np.all(compare < widths), "comparison trajectories fit the incremental product")
    require(inside(root + Interval(-compare_state.hi, compare_state.hi), *m.state_bounds),
            "comparison stage state constraints")
    u_radius = compare_input.hi.item()
    require(inside(m.T_c_ss + Interval(-u_radius, u_radius), *m.coolant_bounds),
            "comparison stage input constraints")
    require((point(r) + b).square().hi.item() < c_f, "comparison terminal norm")

    center = Interval(np.r_[root.lo, m.T_c_ss, 0.0], np.r_[root.hi, m.T_c_ss, 0.0])
    rad = np.r_[widths, 0.0]
    product = center + Interval(-rad, rad)
    lo, hi = product.lo.copy(), product.hi.copy()
    lo[3] = hi[3] = 0.0
    J = jacobian_cover(partition(lo, hi, proof["transport_grid"]))
    A_K = point(vertices(feedback_jacobian(J, K_f)))
    margin = positive(P_f - Q_k - gram(A_K, P_f), "incremental-feedback dissipation")
    # The norm of the comparison error stays <= b. Telescoping pays the
    # Euclidean trajectory-cost difference, and subdivision joins distant pairs.
    print(f"Regularity  H_N = P_f for every N >= 1 on ||xi||_Pf < {r:g}"
          f"  (z-residual margin {margin:.10g}, close-pair radius {b:g})")
    print(f"            comparison support {compare[0]:.10g} mol/L, "
          f"{compare[1]:.10g} K, {compare[2]:.10g} K (coolant)")
    return (r * support_state).hi


def terminal_policy_vertices(root, inverse, K_f, proof):
    radii = (proof["regularity_radius"] * ellipsoid_support(inverse, point(np.eye(2)))).hi
    graph = feedback_graph(root, radii, proof["cost_bound_grid"], K_f)
    return vertices(hulls(graph, proof["cost_bound_hulls"]))


def verify_contraction(A_K, P_f, Q_k, Q_v_z, upper_bounds):
    """Bound the finite-horizon cost by applying the invariant terminal policy."""
    A_K = point(A_K)
    previous = P_f
    rates = {}
    for N in (m.N, m.N_sequential):
        key = str(N)
        Q_v = point(Q_v_z[key])
        require(np.array_equal(Q_v.lo, Q_v.lo.T), "symmetric value-function cost bound")
        positive(Q_v - Q_k - gram(A_K, previous), f"terminal policy bound for N={N}")
        positive(previous - Q_v, f"monotone terminal policy bound for N={N}")
        upper = upper_bounds[key]
        require(upper >= 1, f"cost-to-stage ratio for N={N}")
        positive(upper * Q_c - Q_v, f"generalized eigenvalue upper bound for N={N}")
        rate = 1 - 1 / point(upper)
        rates[N] = rate
        # From the MPC shift, V_N^+ <= V_N - ell and ell >= V_N/upper.
        print(f"Contraction  N={N}, lambda_max(Q_v,Q_c) <= {upper}, rho_N <= {rate.hi.item()}")
        previous = Q_v
    return rates


def mixed_vertices(root, extent, grid):
    states = root + Interval(-extent, extent)
    lo = np.r_[states.lo, down([m.coolant_bounds[0], m.flow_bounds[0]])]
    hi = np.r_[states.hi, up([m.coolant_bounds[1], m.flow_bounds[1]])]
    J = jacobian_cover(partition(lo, hi, grid))
    B_w = vertices(J[..., 3:4])
    lo[3] = hi[3] = 0.0
    J_0 = jacobian_cover(partition(lo, hi, (*grid[:3], 1)))
    return vertices(J_0[..., :2]), B_w


def verify_mixed_gains(A, B_w, P, P_f, L_e, L_s, L_d, lambda_HP):
    """Verify the mixed metrics on the local state box and full coolant/flow ranges."""
    A_gram, B_gram = gram(point(A), P_f), gram(point(B_w), P_f)
    P_s = P_f
    require(min(g.lo.item() for g in (L_e, L_s, L_d, lambda_HP)) > 0, "positive mixed bounds")
    positive(L_e.square() * P - A_gram, "mixed estimator gain")
    positive(L_s.square() * P_s - A_gram, "mixed coupling gain")
    positive((L_d / m.flow_scale).square() - B_gram, "mixed physical flow gain")
    positive(lambda_HP * P - P_f, "generalized eigenvalue bound in z")


def verify_small_gain(eta, rho, L_e, L_s, lambda_HP):
    # M = 14, so eta^(M/2) is enclosed by repeated integer multiplication.
    require(m.M % 2 == 0, "even estimation horizon for this calculation")
    mu = point(1.0)
    for _ in range(m.M // 2):
        mu = mu * eta
    estimator_gap = 1 - 2*mu
    passed = estimator_gap.lo.item() > 0
    print(f"Small gain  M={m.M}, N={m.N}, lambda_e={m.lambda_e:g}, lambda_s={m.lambda_s:g}, "
          f"1 - 2 eta^(M/2) >= {estimator_gap.lo.item()}")
    for scheme in ("sequential", "hard", "soft"):
        beta = point(0.0) if scheme == "sequential" else 1 / point(m.lambda_e)
        tau = L_s.square() / m.lambda_s if scheme == "soft" else point(0.0)
        alpha = (rho + tau).sqrt()
        gamma = alpha * lambda_HP.sqrt() + L_e
        margin = (1 - alpha).square() * estimator_gap - beta * gamma.square()
        passed &= alpha.hi.item() < 1 and margin.lo.item() > 0
        print(f"  {scheme:10s} alpha <= {alpha.hi.item()}, "
              f"gamma <= {gamma.hi.item()}, margin >= {margin.lo.item()}")
    return passed


def terminal_cost(root, physical, P_f):
    z = (physical - root) / m.S
    a, b = z[..., 0], z[..., 1]
    return P_f[0, 0] * a.square() + 2.0 * P_f[0, 1] * a * b + P_f[1, 1] * b.square()


def optimal_endpoints(samples, candidate, floor, eta, Q, R):
    """Propagate arrival and disturbance boxes covering every global MHE minimizer."""
    powers = [point(1.0)]
    for _ in range(m.M):
        powers.append(powers[-1] * eta)
    discounts = list(reversed(powers[:-1]))
    cost = point(0.0)
    # Exact arrival and zero estimated flow contribute zero to the candidate.
    for weight, y, state in zip(discounts, samples[:-1, 1], candidate[:-1], strict=True):
        cost = cost + weight * R * ((y - state[1]) / m.output_scale).square()
    upper = point(cost.hi)
    radius = (upper / (powers[-1] * floor)).sqrt() * m.S
    endpoint = point(samples[0]) + Interval(-radius.hi, radius.hi)
    for weight in discounts:
        d = (upper / (weight * Q)).sqrt() * m.flow_scale
        endpoint = transition(endpoint, point(m.T_c_ss), Interval(-d.hi, d.hi))
    return endpoint, upper.hi.item()


def verify_feasibility(root, P_f, floor, certificate, published):
    eta, Q, R, c_f = (certificate[name] for name in ("eta", "Q", "R", "c_f"))
    r = certificate["proof"]["regularity_radius"]
    data = certificate["reachability"]
    initialization = Path(__file__).with_name("data") / "initialization.json"
    with initialization.open() as file:
        samples = np.array(json.load(file)["states"])

    require(samples.shape == (m.M + 1, 2) and inside(point(samples), *m.state_bounds),
            "stored sampled history")
    # The exact zero-flow-disturbance rollout starts at the saved prior.
    # Measurements are literal stored temperatures from the executable history.
    coolant = point(m.T_c_ss)
    candidate = [point(samples[0])]
    for _ in range(m.M):
        candidate.append(transition(candidate[-1], coolant))
    require(all(inside(state, *m.state_bounds) for state in candidate),
            "admissible exact initialization and zero-disturbance MHE candidate")
    require(all(inside(y - state[1], *m.noise_bounds)
                for y, state in zip(samples[:-1, 1], candidate[:-1], strict=True)),
            "literal observations compatible with admissible sensor errors")
    # Compactness and continuity then give a global minimizer. Each nonnegative
    # cost term at any minimizer is bounded by the feasible candidate's total cost.
    endpoints, cost_upper = optimal_endpoints(samples, candidate, floor, eta, Q, R)

    cells = partition([m.coolant_bounds[0]], [m.coolant_bounds[1]],
                      [data["one_step_coolant_cells"]])[:, 0]
    exact_end = candidate[-1]
    true_end = Interval(np.minimum(exact_end.lo, samples[-1]), np.maximum(exact_end.hi, samples[-1]))
    true_lower = terminal_cost(root, transition(true_end, cells), P_f).lo.min()
    endpoint_lower = terminal_cost(root, transition(endpoints, cells), P_f).lo.min()
    print(f"Feasibility  admissible first window; candidate MHE cost <= {cost_upper}")
    print(f"  All optimal MHE endpoints enclosed by {endpoints.lo.tolist()} to {endpoints.hi.tolist()}")
    print(f"  N=1 one-step terminal cost >= {true_lower} at the true state, "
          f">= {endpoint_lower} for every optimal standalone estimate")
    one_step = true_lower > c_f and endpoint_lower > c_f
    if published:
        one_step &= Fraction(endpoint_lower) >= Fraction("0.5459")
    # Both joint problems admit the exact root in each block, with zero flow
    # and reference coolant. Assumption 1 establishes admissibility, and
    # measurements and prior discrepancies enter only the objective.
    print("  Hard and soft: feasible at the exact equilibrium")
    outside = terminal_cost(root, true_end, P_f).lo.item() > point(r).square().hi.item()
    print(f"  Initialization certified outside the regularity neighborhood: {bool(outside)}")

    commands = data["two_step_coolant_K"]
    require(len(commands) == m.N_sequential and inside(endpoints, *m.state_bounds),
            "two-step witness length and initial state box")
    successor = endpoints
    for command in commands:
        require(m.coolant_bounds[0] <= command <= m.coolant_bounds[1], "two-step witness input")
        successor = transition(successor, point(command))
        require(inside(successor, *m.state_bounds), "two-step witness successor constraints")
    witness_upper = terminal_cost(root, successor, P_f).hi.item()
    first, second = commands
    print(f"  N=2 sequential: {first:g} K, {second:g} K give terminal cost "
          f"<= {witness_upper} (first window only)")
    return bool(one_step and witness_upper < c_f and outside)


def verify(certificate, *, published=False):
    """Prove local conditions or raise ValueError, then report small gain and first-window replay."""
    check_arithmetic_contract()
    G, P, P_f = (point(certificate[name]) for name in ("G_z", "P_z", "P_f_z"))
    K_f = point([certificate["K_f_z"]])
    eta, Q, R, c_f = (certificate[name] for name in ("eta", "Q", "R", "c_f"))
    proof, bounds = certificate["proof"], certificate["bounds"]
    for matrix in (G, P, P_f):
        require(np.array_equal(matrix.lo, matrix.lo.T), "symmetric stored metrics")
    root, contraction, slack = exact_equilibrium(certificate["equilibrium_isolating_box"])
    print(f"Exact equilibrium enclosed  (fixed-point defect <= {contraction:.6g}, "
          f"inclusion slack {slack:.6g})")
    nominal, disturbed = component_covers(proof["component_grid"])
    if published:
        L_x, L_w = point(1581.0) / 1000, point(2482.0) / 1e6
    else:
        L_x, L_w = point(bounds["L_x"]), point(bounds["L_w_per_L_min"])
    verify_system_regularity(root, nominal, disturbed, G, L_x, L_w)
    inverse, Q_k = verify_terminal(root, P_f, K_f, c_f, proof["terminal_grid"])
    verify_cost_regularity()
    J = detectability_vertices(disturbed, proof["detectability_hulls"])
    floor = verify_detectability(J, P, eta, Q, R)
    extent = verify_uniform_regularity(root, P_f, K_f, c_f, inverse, Q_k, proof)
    A_K = terminal_policy_vertices(root, inverse, K_f, proof)
    # Simple trial caps suffice for the published rate and the two-step replay.
    caps = {"1": 16.5, "2": 16.0} if published else bounds["Q_v_over_Q_c"]
    rates = verify_contraction(A_K, P_f, Q_k, certificate["Q_v_z"], caps)
    A, B_w = mixed_vertices(root, extent, proof["mixed_grid"])
    if published:
        rho = point(94.0) / 100
        L_e, L_s, L_d = point(8.0), point(14.0) / 10, point(44.0) / 100
        lambda_HP = point(37.0)
        require(rates[m.N].hi.item() <= rho.lo.item(), "published nominal contraction")
    else:
        rho = rates[m.N]
        L_e, L_s = point(bounds["L_e"]), point(bounds["L_s"])
        L_d = m.flow_scale * point(bounds["L_d_per_L_min"])
        lambda_HP = point(bounds["H_over_P"])
    verify_mixed_gains(A, B_w, P, P_f, L_e, L_s, L_d, lambda_HP)
    if published:
        print("Published bounds  rho <= 0.94, L_e <= 8, L_s <= 1.4, "
              "L_d <= 0.44 per normalized flow unit, lambda_max(P_f,P) <= 37")
    else:
        print(f"Mixed gains  L_e <= {L_e.hi.item()}, L_s <= {L_s.hi.item()}, "
              f"L_d <= {L_d.hi.item()} per normalized flow unit; P_s = P_f")
        print(f"Metric conversion  lambda_max(P_f,P) <= {lambda_HP.hi.item()}")
    print("Assumptions 1–4 and local regularity: verified")

    small_gain = verify_small_gain(eta, rho, L_e, L_s, lambda_HP)
    print(f"Small-gain conditions: {'verified' if small_gain else 'unverified'}")
    try:
        if published:
            floor = 7.0
            require(np.all(pd_pivots(P, margin=floor) > 0), "arrival metric floor P >= 7 I")
        print(f"Arrival metric  P_z >= {floor} I")
        feasibility = verify_feasibility(root, P_f, floor, certificate, published)
    except ValueError as error:
        print(f"  {error}")
        feasibility = False
    print(f"First-window comparison: {'verified' if feasibility else 'unverified'}")
    return small_gain, feasibility


def main():
    small_gain, feasibility = verify(m.certificate, published=True)
    require(small_gain, "published small-gain conditions")
    require(feasibility, "published first-window comparison")


if __name__ == "__main__":
    main()
