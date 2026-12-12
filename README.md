# A unified framework for the theoretical analysis of output-feedback MPC

**Julian D. Schiller, Philipp Buschermöhle, and Matthias A. Müller**

This repository accompanies the manuscript and provides the code for reproducing the numerical results and rigorously verifying Assumptions 1–4 and the small-gain conditions for the considered continuous stirred-tank reactor (CSTR). We compare the three output-feedback MPC schemes based on sequential and joint optimization of moving horizon estimation (MHE) and model predictive control (MPC), considering both hard and soft coupling in the latter case. In addition, we provide supplementary visualizations and routines for certificate synthesis.

## Quick start

Using Python 3.12 and `uv`, execute the following commands from the repository root:

```
uv sync --locked
uv run --locked python verification.py
uv run --locked python simulation.py
uv run --locked python plotting.py
```

These routines do not require an SDP solver or a commercial solver license. The optimization problems are solved using IPOPT, which is included with CasADi.

We simulate the closed loop using the supplied certificates and initialization data and store the resulting trajectories, sampling times, and solver outcomes in `results/cstr_recovery.npz`. Based on these data, the plotting routine reproduces Fig. 1 of the manuscript as a vector PDF (`results/cstr_recovery.pdf`), showing the closed-loop trajectories for hard and soft coupling with $N=1$ over the first 0.75 min. Time zero corresponds to $t=M$ in the manuscript. All generated files in `results/` are excluded from version control.

## Repository structure

| File                                                         | Purpose                                                      |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [model.py](model.py)                                         | CSTR dynamics, normalization, costs, and parameters          |
| [intervals.py](intervals.py), [enclosures.py](enclosures.py), [verification.py](verification.py) | Outward-rounded interval arithmetic, Jacobian covers, and rigorous checks |
| [VERIFICATION.md](VERIFICATION.md)                           | Implementation details of certificate verification and numerical synthesis |
| [synthesis.py](synthesis.py)                                 | Optional semidefinite programs and candidate generation      |
| [controllers.py](controllers.py)                             | Multiple-shooting formulations for MHE and the three MPC schemes |
| [simulation.py](simulation.py), [plotting.py](plotting.py)   | Closed-loop comparison, performance metrics, and manuscript figure |
| [plot_initialization.py](plot_initialization.py), [plot_feasibility.py](plot_feasibility.py) | Supplementary visualizations concerning reactor initialization and initial feasibility |
| [certificates.json](data/certificates.json), [initialization.json](data/initialization.json) | Certificate parameters, settings, and initialization samples |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock)         | Python requirements and locked dependencies                  |

## Expected results

We consider an estimation horizon of $M=14$ and control horizons of $N=1$ and $N=2$. For both joint schemes, we choose $\lambda_e=5\cdot10^5$ and, in the case of soft coupling, $\lambda_s=200$ with $P_s=P_f$. We consider a scenario without process disturbances and measurement noise and simulate the closed loop for up to 65 sampling intervals (3.25 min), stopping if no solution is accepted. The normalized state $\xi$ corresponds to the state $x$ in the manuscript; see [Model and reference data](#model-and-reference-data) for the corresponding coordinate transformations.

| Scheme        | Control horizon | Updates | Estimation RMSE in $\xi$ | Accumulated closed-loop cost |
| ------------- | --------------- | ------- | ------------------------ | ---------------------------- |
| Sequential    | 1               | 0/65    | —                        | —                            |
| Hard coupling | 1               | 65/65   | 0.0160594                | 1.29603                      |
| Soft coupling | 1               | 65/65   | $7.67157\times10^{-6}$   | 1.25123                      |
| Sequential    | 2               | 65/65   | $1.70375\times10^{-9}$   | 0.934832                     |

For $N=1$, soft coupling reduces the root mean square estimation error by more than three orders of magnitude and the accumulated closed-loop cost by approximately 3.46% compared with hard coupling. Increasing the control horizon to $N=2$ renders the sequential scheme feasible and yields an even smaller estimation error and accumulated closed-loop cost in this example.

We assess the numerical solutions obtained with IPOPT based on the solver status, objective terms, and constraint residuals. Moreover, we check the expected number of control updates and the finiteness of the numerical results.

For sequential MHE–MPC with $N=1$, the MHE problem is solved successfully, whereas IPOPT reaches its iteration limit when solving the infeasible nominal MPC problem. All three remaining configurations satisfy the state and input constraints at all sampling instants. Note that the considered initialization lies outside the scope of the local stability guarantees for $N=1$, since $V_1(x_M)=+\infty$.

We evaluate the root mean square estimation error (RMSE) as $\sqrt{T^{-1}\sum_{t=M}^{M+T-1}\lVert \hat\xi_t-\xi_t\rVert_2^2}$, where $T$ denotes the number of applied control inputs. For completeness, we also report the corresponding error in the auxiliary coordinates $z$. The accumulated closed-loop cost is given by $\sum_{t=M}^{M+T-1}\ell(\xi_t,u_t)$, evaluated along the true state and applied input sequences. We check constraint satisfaction at all sampling instants, including the final state. The normalized feasibility tolerance of $10^{-7}$ corresponds to physical tolerances of $1.5625\times10^{-9}$ mol/L for the reactor concentration, $4\times10^{-7}$ K for the reactor temperature, and $8\times10^{-7}$ K for the coolant temperature. The convergence tolerance of IPOPT (`ipopt.tol`) is set to $10^{-8}$.



## Supplementary visualizations

The PNGs below are tracked in `figures/`.

**Initialization history.** We initialize the state estimates $\hat x_0,\ldots,\hat x_{M-1}$ at the corresponding true state samples and apply the constant equilibrium input during the warm-up phase. Time zero corresponds to $t=M$, at which the first optimized control input is to be applied. For the rigorous verification, we use the stored temperature measurements and explicitly account for rounding errors relative to the exact trajectory.

![Initialization history with concentration, reactor temperature, and coolant input](figures/cstr_initialization_history_extended.png)

**Phase portrait.** We illustrate the evolution of the system during the warm-up phase in the state space, together with the admissible set $\mathbb X$, the open-loop unstable equilibrium, the terminal set $\mathbb X_f$, and the neighborhood $\mathcal N$ on which the Lipschitz bound for $S_N=\sqrt{V_N}$ holds uniformly for all $N\geq1$. The streamlines indicate the continuous-time dynamics under the equilibrium input in the absence of disturbances.

![Initialization phase portrait with nominal open-loop streamlines](figures/cstr_initialization_phase_portrait_streamlines.png)

**First-window feasibility.** We illustrate the effect of coupling estimation and control on the feasibility of the optimization problems at $t=M$. For sequential MHE–MPC with $N=1$, the nominal MPC problem is infeasible for every globally optimal solution of the MHE problem. Increasing the control horizon to $N=2$ renders the sequential scheme feasible. With hard coupling, feasibility is achieved in this example at the expense of estimation accuracy, since the state estimate must coincide with a feasible initial state of the nominal MPC problem. Soft coupling avoids this restriction by allowing the estimated and nominal initial states to differ.

Feasibility of both joint optimization problems at $t=M$ follows directly by choosing the equilibrium trajectories as feasible candidates. For the sequential scheme with $N=2$, we establish feasibility by verifying that the input sequence $T_c=314\thinspace \mathrm K$, followed by $T_c=316\thinspace \mathrm K$, yields admissible state predictions terminating in $\mathbb X_f$ for every globally optimal MHE estimate. Note that the figure shows the input sequence obtained by solving the nominal MPC problem numerically.

For the sequential scheme with $N=1$, we illustrate the set of states reachable from the numerically computed MHE estimate by sampling the admissible input interval. Independently of this numerical evaluation, the rigorous interval bounds establish that $V_f(f_0(\hat x_M,u))\geq0.5459>c_f=0.3$ for all $u\in\mathbb U$ and every globally optimal MHE estimate $\hat x_M$. The figure shows the archived interval lower bound rounded down to six decimal places, whereas `verification.py` independently verifies the bound stated in the manuscript. See the [first-window verification notes](VERIFICATION.md#first-window-feasibility) for details.

![First-window feasibility for sequential, hard-coupled, and soft-coupled MPC](figures/cstr_first_window_feasibility.png)

To regenerate the PNGs and vector PDFs in the Git-ignored `results/` directory, run

```
uv run --locked python plot_initialization.py
uv run --locked python plot_feasibility.py
```

The feasibility script solves only the first window. Both scripts use the supplied reference data.

## Model and reference data

We denote the physical state by $p=(C_A,T_R)^\top$ and distinguish between the normalized state $\xi$ used for estimation and control (corresponding to $x$ in the manuscript) and the auxiliary coordinates $z$ used for certificate synthesis and verification. These coordinates are related by

$$
p=p^{\mathrm{ss}}+\mathop{\mathrm{diag}}\nolimits(D)\xi =p^{\mathrm{ss}}+\mathop{\mathrm{diag}}\nolimits(S)z,
$$

where $p^{\mathrm{ss}}$ denotes the physical equilibrium and $D=(1/64,4)$ and $S=(0.075,25)$ are the corresponding scaling vectors.

We discretize the continuous-time system using RK4 with a sampling period of 0.05 min and an integration step size of 0.005 min, assuming piecewise constant inputs and process disturbances. In the implementation, the normalized control input and process disturbance are given by $u=(T_c-T_c^{\mathrm{ss}})/(8\thinspace \mathrm K)$ and $d=w/(10\thinspace \mathrm{L/min})$, respectively. Given the physical measurement $y=T_R+v$, the normalized measurement is $(y-T_R^{\mathrm{ss}})/(5\thinspace \mathrm K)$, with corresponding normalized output $(T_R-T_R^{\mathrm{ss}})/(5\thinspace \mathrm K)$ and measurement noise $v/(5\thinspace \mathrm K)$. Note that in the system equations (1) of the manuscript, $w$, $y$, and $v$ denote the respective normalized quantities.

In normalized coordinates, we choose quadratic costs with $Q_c=I$ and $R_c=1$ for control, and $Q=1$ and $R=8$ for estimation. The estimation cost employs a fading-memory design with $\eta=0.65$.

The file `data/certificates.json` contains the certificate matrices in the auxiliary coordinates $z$ and the associated numerical bounds. In particular, the terminal feedback law in physical coordinates is given by $T_c=T_c^{\mathrm{ss}}+K_{f,z}z$. Given these certificates, `verification.py` independently computes rigorous bounds to verify the sufficient conditions stated in the manuscript. These bounds need not coincide with the archived values. For the rigorous verification, we interpret the stored binary64 coefficients and the RK4 scheme in real arithmetic and center the system at the exact equilibrium, whereas the numerical implementation uses its floating-point approximation. See the [verification notes](VERIFICATION.md) for details on the equilibrium enclosure and the continuous extension of the Arrhenius expression.

The file `data/initialization.json` contains $M+1=15$ physical state samples from the warm-up phase under the constant equilibrium input. We use the first $M$ samples to initialize the historical state estimates and obtain the corresponding temperature measurements. The final sample defines the true initial state at $t=M$. In accordance with the prediction-form MHE formulation in the manuscript, at each time $t\geq M$, we use the prior estimate $\pi_{t-M}=\hat x_{t-M}$ and the input and output data over the interval $[t-M,t-1]$ in their normalized coordinates.

## Optional certificate synthesis

To generate an alternative set of certificates via semidefinite programming, run

```
uv run --locked --extra synthesis python synthesis.py
```

We use CVXPY with CLARABEL to solve the semidefinite programs and store the resulting candidate in `data/synthesized.json` (excluded from version control). We subsequently apply the rigorous verification procedure to establish whether the resulting certificates satisfy Assumptions 1–4 and the small-gain conditions. In addition, we check whether they reproduce the first-window feasibility properties of the considered example.

The simulation uses the original certificates provided in `data/certificates.json`. See the [verification notes](VERIFICATION.md) for details on the synthesis and verification procedures.

## Tests and license

The [controller](test_controllers.py) and [verification](test_verification.py) tests can be executed using

```
uv run --locked python -m unittest -v
```

The code is released under the [MIT license](LICENSE).
