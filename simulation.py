"""Reproduce the manuscript's noise-free CSTR recovery experiment."""

import json
from pathlib import Path

import numpy as np

import model as m
from controllers import controller, feasibility_tol


def simulate(samples, scheme, N):
    solve = controller(scheme, M=m.M, N=N)
    states = [samples[m.M]]
    estimates = list(samples[:m.M])
    inputs = [m.T_c_ss] * m.M
    measurements = samples[:m.M, 1].tolist()
    previous = None
    status = "complete"
    for t in range(m.M, m.M + m.recovery_steps):
        start = t - m.M
        # At time t, the last input and measurement in the window are from t-1.
        result = solve(m.normalized_state(estimates[start]),
                       m.normalized_coolant(np.asarray(inputs[start:t])),
                       m.normalized_output(np.asarray(measurements[start:t])),
                       previous=previous)
        if "x_hat" in result:
            estimates.append(m.physical_state(result["x_hat"]))
        if not result["success"]:
            form, attempts = next(reversed(result["status"].items()))
            status = f"stopped at t={t} ({form}: {attempts[-1]})"
            break

        T_c = float(m.physical_coolant(result["u"]))
        inputs.append(T_c)
        measurements.append(m.measurement(states[-1], 0.0))
        states.append(np.asarray(m.physical_step(states[-1], T_c, 0.0)).ravel())
        previous = result

    return dict(time=m.sampling_time * np.arange(len(states)), states=np.asarray(states),
                estimates=np.asarray(estimates[m.M:]).reshape(-1, 2),
                inputs=np.asarray(inputs[m.M:]), status=status)


def metrics(run):
    states, inputs = run["states"], run["inputs"]
    # Include the final successor when checking the physical sampled state bounds.
    state_violation = np.maximum(0, np.maximum(m.state_bounds[0] - states,
                                               states - m.state_bounds[1]).max(axis=0))
    if not len(inputs):
        return state_violation, None, {}
    input_violation = max(0.0, np.max(m.coolant_bounds[0] - inputs),
                          np.max(inputs - m.coolant_bounds[1]))
    # Pair estimates and true states at the samples with an applied input.
    T = len(inputs)
    error = run["estimates"][:T] - states[:T]
    rms_z = np.sqrt(np.mean(np.sum((error / m.S)**2, axis=1)))
    rms_xi = np.sqrt(np.mean(np.sum((error / m.D)**2, axis=1)))
    xi, u = m.normalized_state(states[:T]), m.normalized_coolant(inputs)
    J_cl = np.einsum("ni,ij,nj->", xi, m.Q_c, xi) + m.R_c * (u @ u)
    return state_violation, input_violation, dict(rms_z=rms_z, rms_xi=rms_xi, J_cl=J_cl)


def main():
    root = Path(__file__).parent
    samples = np.asarray(json.loads((root / "data" / "initialization.json").read_text())["states"])
    data = {"p_ss": m.p_ss, "coolant_upper": m.coolant_bounds[1]}
    scores = {}
    reproduced = True
    # Convert the normalized solver feasibility tolerance to physical units.
    state_tol = feasibility_tol * m.D
    coolant_tol = feasibility_tol * m.coolant_scale
    for scheme, N in (("sequential", m.N), ("hard", m.N), ("soft", m.N),
                      ("sequential", m.N_sequential)):
        key = f"{scheme}_N{N}"
        run = simulate(samples, scheme, N)
        data.update({f"{key}_{name}": value for name, value in run.items()})
        T = len(run["inputs"])
        state_violation, input_violation, row = metrics(run)
        scores[key] = row
        finite = all(np.isfinite(run[name]).all() for name in ("states", "estimates", "inputs"))
        finite &= np.isfinite(list(row.values())).all()
        within_bounds = (np.all(state_violation <= state_tol)
                         and (input_violation is None or input_violation <= coolant_tol))
        reproduced &= finite and within_bounds
        print(f"{key}  {T}/{m.recovery_steps} updates, {run['status']}")
        print(f"  Maximum sampled state violations {state_violation[0]:g} mol/L, "
              f"{state_violation[1]:g} K")
        if T:
            print(f"  RMS z={row['rms_z']:.9g}, RMS xi={row['rms_xi']:.9g}, "
                  f"J_cl={row['J_cl']:.9g}, maximum coolant violation {input_violation:g} K")
        if not finite:
            print("  Numerical check failed: nonfinite trajectory or metric")
        if not within_bounds:
            print("  Numerical check failed: sampled physical constraint violation exceeds tolerance")
        if key == "sequential_N1":
            reproduced &= T == 0 and len(run["estimates"]) == 1
            if T == 0 and len(run["estimates"]) == 1:
                print("  Kept the standalone MHE estimate. See verification.py for the infeasibility proof.")
        else:
            reproduced &= T == m.recovery_steps

    destination = root / "results"
    destination.mkdir(exist_ok=True)
    np.savez(destination / "cstr_recovery.npz", **data)
    if reproduced:
        hard, soft = scores["hard_N1"], scores["soft_N1"]
        with np.errstate(divide="ignore", invalid="ignore"):
            factor_z = hard["rms_z"] / soft["rms_z"]
            factor_xi = hard["rms_xi"] / soft["rms_xi"]
            cost_reduction = 100 * (1 - soft["J_cl"] / hard["J_cl"])
        if not np.isfinite([factor_z, factor_xi, cost_reduction]).all():
            raise SystemExit("Recovery comparison produced nonfinite metrics.")
        print(f"Soft versus hard  RMS reduction {factor_z:.1f}× in z, "
              f"{factor_xi:.1f}× in xi, cost reduction {cost_reduction:.3f}%")
    else:
        raise SystemExit("Recovery outcomes differ from the manuscript. See the saved run statuses.")


if __name__ == "__main__":
    main()
