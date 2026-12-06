# 1D Staggered-Grid Yee-FDTD Solver for Maxwell's Equations

Numerical verification of the second-order staggered-grid **Yee Finite-Difference Time-Domain (FDTD)** scheme for 1D transverse electromagnetic wave propagation in a lossless, homogeneous dielectric medium ($\varepsilon_r = 2.25$, $\mu_r = 1$, $c = 1/\sqrt{\varepsilon_r}$) on $\Omega = [0, 1]$ with periodic boundary conditions.

Both **Python (`NumPy` / `Matplotlib`)** and **MATLAB / GNU Octave** implementations are provided to verify three foundational analytical properties of the Yee discretization:
1. **Second-order $O(\Delta x^2, \Delta t^2)$ convergence** in the discrete $L^2$ norm.
2. **Long-time discrete electromagnetic energy conservation** to machine precision ($\sim 10^{-15}$ relative drift).
3. **Sharp Courant–Friedrichs–Lewy (CFL) stability threshold** at $S = c\Delta t/\Delta x = 1$.

---

## Mathematical Formulation

In normalized units ($\varepsilon_0 = \mu_0 = 1$), 1D transverse Maxwell's equations in a lossless dielectric with relative permittivity $\varepsilon_r$ take the first-order hyperbolic form:

$$\frac{\partial E_z}{\partial t} = \frac{1}{\varepsilon_r}\frac{\partial H_y}{\partial x}, \qquad \frac{\partial H_y}{\partial t} = \frac{\partial E_z}{\partial x}, \qquad x \in [0, 1], \; t > 0.$$

Using interleaved (staggered) spatial grids $x_i = i\Delta x$ for $E_z^n(i) \approx E_z(x_i, n\Delta t)$ and $x_{i+1/2} = (i + \tfrac{1}{2})\Delta x$ for $H_y^{n+1/2}(i + \tfrac{1}{2}) \approx H_y(x_{i+1/2}, (n+\tfrac{1}{2})\Delta t)$, the leapfrog Yee scheme advances the fields via:

$$H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) = H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right) + \frac{\Delta t}{\Delta x}\Big(E_z^n(i+1) - E_z^n(i)\Big),$$

$$E_z^{n+1}(i) = E_z^n(i) + \frac{\Delta t}{\varepsilon_r \Delta x}\left(H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) - H_y^{n+1/2}\!\left(i-\tfrac{1}{2}\right)\right).$$

Under the CFL stability condition $S = \frac{c\Delta t}{\Delta x} \le 1$, the scheme preserves the exact discrete staggered energy functional:

$$\mathcal{E}^n = \frac{\Delta x}{2}\sum_{i=0}^{N_x-1}\left(\varepsilon_r \big(E_z^n(i)\big)^2 + H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right)H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right)\right).$$

---

## Numerical Verification Results

### 1. Second-Order $O(\Delta x^2, \Delta t^2)$ $L^2$-Error Convergence
Tested against the exact standing-wave solution $E_z(x, t) = \sin(2\pi x)\cos(\omega t)$, $H_y(x, t) = \sqrt{\varepsilon_r}\cos(2\pi x)\sin(\omega t)$ ($\omega = 2\pi c$, $\varepsilon_r = 2.25$, $c = 2/3$) at Courant number $S = 0.5$ up to $T = 0.375$:

| Grid Size ($N_x$) | Spatial Step ($\Delta x$) | Discrete $L^2$ Error | Empirical Order |
| :---: | :---: | :---: | :---: |
| 32 | 0.03125 | $1.380828 \times 10^{-3}$ | — |
| 64 | 0.01563 | $3.398235 \times 10^{-4}$ | 2.023 |
| 128 | 0.00781 | $8.429286 \times 10^{-5}$ | 2.011 |
| 256 | 0.00391 | $2.099094 \times 10^{-5}$ | 2.006 |
| 512 | 0.00195 | $5.237489 \times 10^{-6}$ | 2.003 |

### 2. Long-Time Discrete Energy Conservation
* **Parameters:** $N_x = 128$, Courant number $S = 0.8$, final time $T = 100.0$ ($12,800$ time steps).
* **Initial Energy:** $\mathcal{E}^0 = 0.562283182117$.
* **Maximum Relative Drift:** $\max_n |\mathcal{E}^n - \mathcal{E}^0| / \mathcal{E}^0 = 2.172 \times 10^{-15}$ (floating-point machine precision).

### 3. CFL Stability Threshold ($S \le 1$)
* **Sub-CFL ($S = 0.99$, $T = 3.0$):** Final energy remains bounded at $\mathcal{E}^N = 0.562168$.
* **Super-CFL ($S = 1.01$, $T = 3.0$):** Onset of exponential numerical instability ($\mathcal{E}^N \approx 8.49 \times 10^{12}$).

![Verification Plots](yee_fdtd_verification.png)

---

## Repository Structure & Usage

* `yee_fdtd_1d.py` — Python implementation (`NumPy`, `Matplotlib`).
* `yee_fdtd_1d.m` — MATLAB / GNU Octave implementation.
* `yee_fdtd_verification.png` — Three-panel convergence, energy conservation, and CFL stability figure.

### Run in Python
```bash
pip install numpy matplotlib
python yee_fdtd_1d.py
