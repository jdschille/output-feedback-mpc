"""CSTR model and fixed design for the NMPC 2027 numerical example."""

import json
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.optimize import root

# Time is in minutes, temperature in K, and concentration in mol/L.
q, V = 100.0, 100.0                 # L/min, L
C_Af, T_f = 0.9, 350.0
UA, k_0, E_over_R = 5.0e4, 7.2e10, 8750.0
delta_H, rho_m, C_p = -5.0e4, 1000.0, 0.239
T_c_ss = 311.1
state_bounds = np.array([[0.12, 370.0], [0.17, 380.0]])
coolant_bounds = (305.0, 317.0)
flow_bounds = (-10.0, 10.0)         # L/min relative to q
noise_bounds = (-0.02, 0.02)        # K

sampling_time = 0.05
rk4_substeps = 10
rk4_step = sampling_time / rk4_substeps

# Physical p = p_ss + S z = p_ss + D xi, with proof state z and MPC state xi.
# S and D below store the diagonals of the scaling matrices.
S = np.array([0.075, 25.0])
D = np.array([1 / 64, 4.0])
coolant_scale, flow_scale, output_scale = 8.0, 10.0, 5.0

M, N, N_sequential = 14, 1, 2
recovery_steps = 65
lambda_e, lambda_s = 500000.0, 200.0
Q_c, R_c = np.eye(2), 1.0

heat_capacity = rho_m * C_p
heat_per_concentration = -delta_H / heat_capacity


def rk4(rhs, p, T_c, w, substeps=rk4_substeps):
    """Advance by fixed RK4 substeps with held physical coolant and flow disturbance."""
    for _ in range(substeps):
        k1 = rhs(p, T_c, w)
        k2 = rhs(p + rk4_step / 2 * k1, T_c, w)
        k3 = rhs(p + rk4_step / 2 * k2, T_c, w)
        k4 = rhs(p + rk4_step * k3, T_c, w)
        p = p + rk4_step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return p


def _physical_maps():
    p, T_c, w = ca.SX.sym("x", 2), ca.SX.sym("u"), ca.SX.sym("w")
    C_A, T_R = p[0], p[1]
    a = (q + w) / V
    reaction = k_0 * ca.exp(-E_over_R / T_R) * C_A
    concentration_feed = a * (C_Af - C_A)
    thermal_feed = a * (T_f - T_R)
    jacket_heat = UA / (V * heat_capacity) * (T_c - T_R)
    C_A_dot = concentration_feed - reaction
    T_R_dot = thermal_feed + heat_per_concentration * reaction + jacket_heat

    arguments = [p, T_c, w]
    rhs = ca.Function("physical_rhs", arguments, [ca.vertcat(C_A_dot, T_R_dot)])

    # In the interval proof, the energy coordinate is T_R + heat_per_concentration * C_A.
    # Its derivative cancels the reaction. The arguments here still use physical T_R.
    energy_dot = thermal_feed + heat_per_concentration * concentration_feed + jacket_heat
    energy_rhs = ca.Function("energy_rhs", arguments, [ca.vertcat(C_A_dot, energy_dot)])

    p, T_c, w = ca.SX.sym("x", 2), ca.SX.sym("u"), ca.SX.sym("w")
    advance = ca.Function("physical_rk4", [p, T_c, w], [rk4(rhs, p, T_c, w)])

    p, T_c, w = ca.SX.sym("x", 2), ca.SX.sym("u"), ca.SX.sym("w")
    arguments = [p, T_c, w]
    T_R = p[1]
    f_c = ca.Function("physical_continuous", arguments, [rhs(*arguments)], ["x", "u", "w"], ["dx"])
    f_d = ca.Function("physical_discrete", arguments, [advance(*arguments)], ["x", "u", "w"], ["x_next"])
    h_p = ca.Function("physical_output", [p, T_c], [T_R], ["x", "u"], ["y"])
    return f_c, f_d, h_p, energy_rhs


physical_rhs, physical_step, physical_output, energy_rhs = _physical_maps()


def equilibrium():
    """Find the numerical center of the unstable steady state near the seed."""
    seed = np.array([0.145, 375.0])

    def residual(z):
        return physical_rhs(seed + S * z, T_c_ss, 0).full().ravel() / S

    solution = root(residual, np.zeros(2), tol=1e-11)
    error = np.linalg.norm(residual(solution.x), ord=np.inf)
    if not np.isfinite(error) or error > 1e-10:
        raise RuntimeError(f"CSTR equilibrium residual {error:.3g}: {solution.message}")
    return seed + S * solution.x


# The mathematical center is the exact root in the stored isolating box.
# The result of equilibrium() is the floating-point offset for execution.
p_ss = equilibrium()


def physical_state(xi):
    return p_ss + D * xi


def normalized_state(p):
    return (p - p_ss) / D


def physical_coolant(u):
    return T_c_ss + coolant_scale * u


def normalized_coolant(T_c):
    return (T_c - T_c_ss) / coolant_scale


def measurement(p, v):
    return p[1] + v


def normalized_output(y):
    return (y - p_ss[1]) / output_scale


# MPC coordinates. The physical flow disturbance is w = flow_scale * d.
xi, u, d = ca.MX.sym("xi", 2), ca.MX.sym("nu"), ca.MX.sym("d")
p, T_c = physical_state(xi), physical_coolant(u)
f = ca.Function("normalized_rk4", [xi, u, d], [
    normalized_state(physical_step(p, T_c, flow_scale * d)),
])
h = ca.Function("normalized_temperature", [xi, u], [
    normalized_output(physical_output(p, T_c)),
])

with (Path(__file__).with_name("data") / "certificates.json").open() as file:
    certificate = json.load(file)

# The file stores only the defining z-coordinate matrices, where z = diag(D/S) xi.
# These pullbacks are for floating-point execution. Proofs use the exact congruence.
T = D / S
P = np.outer(T, T) * certificate["P_z"]
P_f = np.outer(T, T) * certificate["P_f_z"]
K_f = np.asarray(certificate["K_f_z"]) * T / coolant_scale
Q, R, eta = (certificate[key] for key in ("Q", "R", "eta"))
c_f = certificate["c_f"]
P_s = P_f
