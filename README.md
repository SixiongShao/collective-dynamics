# Inferring Type Distributions and Interaction Laws from Collective Dynamics

A density movie shows where a crowd moves. Can it also tell us which hidden groups make up the crowd, and how one group influences another? This Python project addresses that inverse problem for interacting particles. It takes frequent, unlabeled snapshots of the **same finite population** and estimates two things: a coarse spatial distribution for each type over time, and a directed interaction law for each ordered pair of types.

![Three-type rotor showing the observed mixture, true type distributions, separated distributions and an independent forward simulation](results/2d/p3_rotor/p3_rotor.gif)

In the movie, the grayscale panel is the observable input. Colors in the simulation truth are available for evaluation. The separation panel uses new observations in each time interval. The forecast starts from an estimated initial distribution and uses the learned laws to evolve on its own. [Read the paper and proofs](docs/Report.pdf).

## The model

Particles have fixed hidden types and move in a periodic domain. Type $a$ has a known mass fraction $f_a$ and diffusion tensor $D_a$. The unknown measure $\mu_a(t)$ assigns mass to locations and integrates to $f_a$. The camera sees their sum $\mu(t)=\sum_a\mu_a(t)$. The estimator recovers distributions at finite resolution. It does not assign labels to individual particles.

A type-$b$ source at $y$ influences a type-$a$ target at $x$ through the vector $K_{ab}(x-y)$. Averaging over source positions gives the target's drift,

$$
v_a(x,t)=\sum_b\int K_{ab}(x-y)\,\mu_b(t,\mathrm dy).
$$

The order matters: $K_{12}$ is the effect of type 2 on type 1. The reverse effect can have a different strength or direction. Each particle also receives an independent Brownian displacement with covariance $2D_a\,\mathrm dt$.

## How the algorithm works

### 1. Use fluctuations to separate the types

A Fourier moment $Y_k(t)$ summarizes one spatial pattern in the observed movie. It is the sum of the hidden type moments $m_a(k,t)$. The total gives one equation; the synchronized fluctuations of two observed moments give another:

$$
\frac{N}{2}\frac{\mathrm d}{\mathrm dt}[Y_p,\overline{Y_q}]_t
=\sum_a(p^\top D_aq)\,m_a(p-q,t).
$$

Here $N$ is the particle count and the bracket measures how the two moments fluctuate together. For a desired spatial frequency $k$, choose several probe pairs with $p-q=k$. Each pair measures the same hidden moments with different, known diffusion weights. On a short time block the algorithm centers the increments, multiplies simultaneous pairs, and solves the resulting linear equations while preserving the observed total. Repeating this across frequencies and taking a tapered inverse Fourier sum yields one density map per type.

The diffusion tensors must supply independent contrasts. In 2D, the total and the $xx$, $yy$, and $xy$ fluctuations can distinguish up to four types at a given frequency. In 3D the corresponding ceiling is seven. Reaching either limit requires sufficient probe directions and well-conditioned equations. [Separation implementation](src/collective_dynamics/directional_mixtures.py)

### 2. Use collective motion to identify the interactions

Write the force as a sum of candidate spatial patterns, $K_{ab}(r)=\sum_\ell c_{ab\ell}B_\ell(r)$. Given the separated type distributions, the response to one unit of pattern $B_\ell$ can be calculated before its coefficient is known. For a smooth spatial measurement $g$, that response is

$$
G_{ab\ell,g}(t)=\iint \nabla g(x)\cdot B_\ell(x-y)\,\mu_a(t,\mathrm dx)\,\mu_b(t,\mathrm dy).
$$

The inner average asks what velocity the source distribution produces at $x$. The target average asks how much that velocity would change the measured density. Over a longer time window, the algorithm measures the change in $g$, subtracts the drift predicted by diffusion, and fits a weighted sum of these responses to the remainder. Integrating against a smooth time weight avoids differentiating noisy density estimates directly. Stacking windows, spatial probes, and independent fitting movies produces a regularized regression for the coefficients. The 2D rotor compares independent pair coefficients with a fit that shares one spatial shape across pairs. [Kernel fit and forecast](src/collective_dynamics/moving_2d.py)

**Separating types and identifying their interactions require different information.** Even when the diffusion tensors distinguish two types, their forces can look alike if the source distributions stay close together. In a paired control, randomly reassigning the initial types preserved the initial pooled image exactly. The error in the nine fitted interaction fields rose from **6.84% to 53.74%**, even as the absolute density error fell. [Mixed-start comparison and baseline](results/README.md#mixed-start-rotor)

## Run the project

From a checkout, create a virtual environment with Python 3.11 or later. On Windows:

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe examples/moving_types_2d.py
~~~

On macOS or Linux, use:

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python examples/moving_types_2d.py
~~~

The default example **refits the three-type rotor from the saved regression data** and scores the saved held-out density estimates. It writes to `outputs/2d/p3_rotor/refit.json`. To generate particles, recover the types from pooled observations, fit interactions, and perform independent forecasts from scratch, run `examples/moving_types_2d.py --stage simulate`. In VS Code, select the checkout's virtual environment, open an example, and choose **Run Python File** or **Start Debugging → Python File**.

## Where to go next

- [Read the mathematical report](docs/Report.pdf). Appendix A gives the four proofs.
- [Use the estimator with your own observations](docs/using-the-estimator.md) for array shapes, mode selection, and the separation and regression calls.
- [Browse the selected outputs and reproduction commands](results/README.md) for the 1D introduction, principal 2D cases, mixed-start experiment, and 3D extension.
