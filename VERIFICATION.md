# Certificate verification and synthesis

We describe the computational methods used to construct and rigorously verify the certificates for the CSTR example. We first introduce the interval-based verification methodology and its application to the theoretical conditions of the manuscript for given certificates. We then describe the optional numerical synthesis of candidate certificates via semidefinite programming and LQR design. Finally, we detail the rigorous verification of the first-window feasibility properties of the numerical example.



## Model and polytopic enclosures

For the rigorous verification, we interpret the stored binary64 coefficients and the RK4 scheme in real arithmetic. Using the [Krawczyk method (Moore et al., 2009, Section 8.2)](https://doi.org/10.1137/1.9780898717716.ch8), we certify the existence and uniqueness of the physical equilibrium within a prescribed interval box and center the system at this equilibrium, ensuring $f(0,0,0)=0$ and $h(0,0)=0$. We extend the dynamics continuously outside the physically relevant temperature range by replacing the temperature in the denominator of the Arrhenius expression by $\max(T_R,300\thinspace \mathrm K)$. All enclosed RK4 stages satisfy $T_R>300\thinspace \mathrm K$, where the extension is smooth and coincides with the original dynamics.

We perform the verification in auxiliary coordinates $z=T\xi$ with $T=\mathop{\mathrm{diag}}\nolimits(D/S)$ (elementwise division); see the [coordinate definitions in the README](README.md#model-and-reference-data). The weight matrices are transformed via congruence, e.g., $P=T^\top P_zT$. We denote the Jacobian blocks of the discrete-time dynamics by $A$, $B_{T_c}$, and $B_w$, corresponding to the auxiliary state, physical coolant input, and physical flow disturbance, respectively. The Jacobian block corresponding to the normalized process disturbance is $10B_w$. The normalized terminal feedback gain is given by $K_f=K_{f,z}T/8$.

To construct polytopic Jacobian enclosures, we employ interval extensions and domain subdivision following [Moore et al. (2009, Sections 5.4 and 6.2)](https://doi.org/10.1137/1.9780898717716). Specifically, we partition the relevant domains into closed interval boxes with shared boundaries and propagate interval values and gradients through the RK4 scheme.

To reduce interval overestimation, we exploit the energy coordinate $\zeta=T_R+aC_A$, where $a=-\Delta H/(\rho_m C_p)$ denotes the corresponding stored binary64 coefficient. In the transformed coordinates $(C_A,\zeta)$, the reaction terms cancel exactly in the dynamics of $\zeta$, thereby mitigating the dependency problem in interval evaluation. Since the coordinate transformation is linear and invertible, it preserves the RK4 discretization in exact arithmetic. To further reduce overestimation, we intersect the natural interval enclosures at each RK4 stage with mean-value enclosures centered at the corresponding stage of the cell midpoint trajectory.

By matrix convexity of $J\mapsto J^\top PJ$ for $P\succeq0$, a common upper bound verified at all vertices of a Jacobian enclosure also holds throughout the enclosure. Hence, finitely many matrix inequality checks suffice to certify the desired inequalities over the continuous domains. We check positive definiteness of the resulting matrix residuals using interval LDL factorizations with outward rounding. For the i-IOSS certificate, we additionally verify the certified positive definiteness margin by applying Sylvester's criterion to the shifted residual matrices using exact binary rational arithmetic.



## Certificate verification

### Assumptions 1–4

- **Assumption 1 (System regularity).** We verify admissibility of the centered origin and separately bound the nominal state increment and the disturbance-induced increment in (2). The corresponding Jacobian enclosures cover the full admissible state and input sets and, for the latter bound, the full disturbance set. We verify that $L_x=1.581$ and $L_w=0.02482$ are valid bounds in normalized coordinates.

- **Assumption 2 (Terminal ingredients).** We verify state and input admissibility on the terminal ellipsoid using its support function. For the terminal closed-loop Jacobian $A_K=A+B_{T_c}K_{f,z}$, we verify

  $$\displaystyle P_{f,z}-Q_{K,z}-A_K^\top P_{f,z}A_K\succ0,$$
  
  where $Q_{K,z}$ represents $Q_c+K_f^\top R_cK_f$ in auxiliary coordinates. This establishes the terminal decrease condition (3) with a quadratic margin and, consequently, invariance of $\mathbb X_f$.
  
- **Assumption 3 (Cost regularity).** The required bounds follow directly from the reverse triangle inequality with $Q_\ell=I$ and $Q_f=P_f$ on $\mathcal O=\mathop{\mathrm{int}}\nolimits(\mathbb X_f)$.

- **Assumption 4 (Exponential detectability).** We verify the differential form of (4) over the admissible state, input, and disturbance sets, i.e.,

  $$\displaystyle J^\top P_zJ\preceq \mathop{\mathrm{diag}}\nolimits(\eta P_z+200C^\top C,Q),$$

where $J=[A,10B_w]$ and $C=[0,1]$. The factor $200$ results from the measurement normalization and the weight $R=8$.

### Uniform value-function regularity

Following Remark 7 and Appendix A.2 of the extended manuscript, we verify $H_N=P_f$ for all $N\geq1$ on $\mathcal N=\lbrace\xi:\lVert \xi\rVert_{P_f}\lt r\rbrace$ with $r=0.26$. Using $V_N(\xi)\leq V_f(\xi)\lt r^2$ and considering close pairs with initial $P_f$-distance at most $b=0.01$, we verify state and input admissibility of the comparison trajectories, terminal admissibility $(r+b\lt \sqrt{c_f})$, and the differential counterpart of

$$
\lVert e_{k+1}\rVert_{P_f}^2 +\lVert e_k\rVert_{Q_c}^2 +\lVert K_fe_k\rVert_{R_c}^2 \leq\lVert e_k\rVert_{P_f}^2
$$

on the corresponding convex state-input domain, where $e_k$ denotes the difference between the comparison and optimal state trajectories and the comparison input is $u'_k=u_k+K_fe_k$. Segment subdivision extends the Lipschitz bound to all pairs in $\mathcal N$.

### Nominal contraction and small-gain conditions

Exploiting the invariance of $\mathcal N$ under the terminal feedback law, we obtain quadratic upper bounds on $V_N$ for $N=1$ and $N=2$ by verifying

$$
Q_{v,z}(j+1)\succeq Q_{K,z}+A_K^\top Q_{v,z}(j)A_K
$$

over the terminal feedback graph restricted to a box enclosing $\mathcal N$ for $j=0,1$, starting from $Q_{v,z}(0)=P_{f,z}$. We additionally check $Q_{v,z}(j+1)\preceq Q_{v,z}(j)$.

The verified bounds $Q_{v,z}(N)\preceq\bar\lambda Q_{c,z}$, with $Q_{c,z}=T^{-\top}Q_cT^{-1}$, yield the nominal contraction bounds $\rho=1-1/\bar\lambda$. We use $\bar\lambda=16.5$ for $N=1$ and $\bar\lambda=16$ for $N=2$. In particular, we can choose $\rho=0.94$ for $N=1$, as in the manuscript.

To obtain the constants in (18)–(20), we construct Jacobian enclosures on a physical state box containing $\mathcal N$ and the full admissible input set, additionally including the full disturbance set for the disturbance gain. With $H_N=P_s=P_f$, we verify

$$
L_e=8,\quad L_s=1.4,\quad L_d=0.44, \quad\lambda_{\max}(H_N,P)\leq37.
$$

Using these constants and $\rho=0.94$, we verify the small-gain conditions (28)–(30) for all three schemes with $N=1$ by interval arithmetic. For $N=2$, we separately verify the nominal contraction bound.



## Numerical certificate synthesis

We construct candidate certificates in four successive steps using discrete-time LQR design and semidefinite programming (SDP). The SDPs are formulated in the auxiliary coordinates $z$ and use the polytopic Jacobian enclosures described above. The synthesis procedure is sequential: the individual design objectives serve as surrogates for the final small-gain conditions, which are checked separately.

### System regularity metric

To obtain $G_z$, we seek a small nominal growth factor $L_x$ by solving a generalized eigenvalue minimization problem; see [Boyd et al. (1994, Section 2.2.3)](https://web.stanford.edu/~boyd/lmibook/). We employ a bisection search and, for each fixed candidate $L$, solve the SDP

$$
\begin{aligned}
\max_{G_z,\mu}\quad &\mu\\
\text{s.t.}\quad
&L^2G_z-A_i^\top G_zA_i\succeq\mu I,
\quad\forall i,\\
&\mathop{\mathrm{tr}}\nolimits(G_z)=2,\\
&G_z\succeq0.15I,
\end{aligned}
$$

where $A_i$ are vertices of the nominal Jacobian enclosures. The trace constraint fixes the scaling, while the lower bound prevents ill-conditioning of the metric. After rounding and rescaling the resulting matrix, we compute candidate bounds on $L_x$ and the physical flow gain $L_w/10$ using the corresponding Jacobian vertices.

### i-IOSS Lyapunov function

To construct a quadratic i-IOSS Lyapunov function, we employ the differential LMI condition established in [Schiller et al. (2023, Corollary 3)](https://doi.org/10.1109/TAC.2023.3280344). For fixed $G_z$, $\eta$, $Q$, and $R$, we construct the estimator metric by maximizing its alignment with the system regularity metric. Specifically, we solve the SDP

$$
\begin{aligned}
\max_{\bar P,a}\quad &a\\
\text{s.t.}\quad
&\bar P\succeq aG_z,\\
&\mathop{\mathrm{tr}}\nolimits(\bar P)=2,\\
&\bar P\succeq0.1I,\\
&\begin{bmatrix}
\Sigma(\bar P)&J_i^\top\bar P\\
\bar PJ_i&\bar P
\end{bmatrix}\succeq10^{-4}I,
\quad\forall i,
\end{aligned}
$$

where $J_i$ are vertices of the disturbed Jacobian enclosures and

$$
\Sigma(\bar P)=
\mathop{\mathrm{diag}}\nolimits
\left(
\eta\bar P+\frac{200}{16}C^\top C,
\frac{Q}{16}
\right).
$$

The block matrix inequality is a strictly margined Schur complement formulation of the differential i-IOSS condition. Maximizing $a$ improves the lower bound on the estimator metric relative to the system regularity metric. We solve the SDP with the supply weights $Q/16$ and $R/16$ and recover $P_z$ by multiplying the rounded solution $\bar P$ by 16, consistently restoring the original supply weights.

### Terminal ingredients 

Following the standard design of terminal ingredients based on local linearization (see [Rawlings et al., 2nd ed., Section 2.5.5](https://sites.chemengr.ucsb.edu/~jbraw/mpc/index.html)), we linearize the discrete-time nominal dynamics at the numerical equilibrium and compute the terminal feedback gain via LQR design using the stage cost weights $Q_c$ and $R_c$. We scale the corresponding Riccati solution by 1.25 to obtain $P_f$, while retaining the LQR feedback gain. The terminal weight and feedback gain are subsequently transformed to the auxiliary coordinates.

### Quadratic value-function bounds

To improve the nominal contraction factor in Lemma 8 of the manuscript, we construct quadratic upper bounds on the cost associated with applying the terminal feedback law. Starting from $Q_{v,z}(0)=P_{f,z}$, we construct $Q_{v,z}(j+1)$ successively by imposing

$$
\begin{aligned}
Q_{v,z}(j+1)&\succeq
Q_{K,z}+A_{K,i}^\top Q_{v,z}(j)A_{K,i},
\quad\forall i,\\
Q_{v,z}(j+1)&\preceq Q_{v,z}(j),\\
Q_{v,z}(j+1)&\preceq\bar\lambda Q_{c,z},
\end{aligned}
$$

where $A_{K,i}$ are vertices of the terminal closed-loop Jacobian enclosures. We seek a small $\bar\lambda$ to improve the nominal contraction bound. In the numerical SDP formulation, we use midpoint approximations of the interval cost matrices, scale the inequalities for conditioning, and introduce strict margins. We minimize the scaled upper bound with a secondary trace penalty to favor smaller matrices. The resulting matrices are subsequently checked against the rigorous interval enclosures.

Given these matrices, we compute candidate bounds on the remaining constants using generalized eigenvalue computations and the corresponding Jacobian enclosures, allowing additional slack for the subsequent verification.

The numerical SDP solutions serve only as candidate certificates. Their validity is established independently by the rigorous verification procedure. Synthesis succeeds if the local certificate checks and small-gain conditions pass. The first-window feasibility properties are assessed separately.



## First-window feasibility

We use the first $M=14$ stored temperature samples as measurements in the prediction-form MHE problem. Starting from the stored prior estimate, we propagate interval enclosures of the exact trajectory under the equilibrium input and zero process disturbance to verify Assumption 5. We bound the measurement residuals arising from rounding errors and verify their compatibility with the physical measurement noise interval $[-0.02,0.02]\thinspace \mathrm K$.

**Enclosure of globally optimal MHE estimates.** We compute an upper bound $B_{\mathrm e}$ on the estimation cost of the exact initialization trajectory, which is a feasible candidate for the standalone MHE problem. By optimality and nonnegativity of the individual cost terms, this yields the bounds

$$
\sqrt{\frac{B_{\mathrm e}}{p_{\min}\eta^M}}, \qquad 10\sqrt{\frac{B_{\mathrm e}}{Q\eta^{M-k-1}}}
$$

on the Euclidean displacement from the stored prior estimate in auxiliary coordinates and the magnitude of the physical flow disturbance (in L/min) at $k\in[0,M-1]$, respectively. Here, $P_z\succeq p_{\min}I$, with $p_{\min}=7$ for the supplied certificates. Propagating the corresponding interval boxes yields an enclosure of all globally optimal standalone MHE estimates $\hat x_M$.

**Sequential MHE–MPC with $N=1$.** We partition the admissible coolant temperature interval into 128 closed subintervals and compute lower bounds on the terminal cost of the corresponding one-step successors. For the supplied certificates, we verify

$$
V_f(f_0(\hat x_M,u))\geq0.5459>c_f
$$

for every globally optimal standalone MHE estimate $\hat x_M$ and every $u\in\mathbb U$, thus establishing infeasibility of the nominal MPC problem. We additionally verify $V_1(x_M)=+\infty$ and $x_M\notin\mathcal N$ for both the stored final state sample and the endpoint of the exact initialization trajectory.

**Joint MHE–MPC with $N=1$.** Feasible candidates for both joint schemes at $t=M$ are given by the equilibrium trajectories for estimation and control, with equilibrium inputs and zero estimated disturbances.

**Sequential MHE–MPC with $N=2$.** We verify that applying the coolant temperatures 314 K and 316 K successively to the entire enclosure of globally optimal MHE estimates yields admissible state predictions terminating in $\mathbb X_f$, thus establishing feasibility at $t=M$ independently of the numerical optimizer.
