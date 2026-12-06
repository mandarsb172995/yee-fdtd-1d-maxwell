# 1D Staggered-Grid Yee-FDTD Solver for Maxwell's Equations

A rigorous numerical verification of the second-order staggered-grid **Yee Finite-Difference Time-Domain (FDTD)** scheme for 1D transverse electromagnetic wave propagation in a lossless, homogeneous dielectric medium ($\varepsilon_r = 2.25$, $\mu_r = 1$, $c = 1/\sqrt{\varepsilon_r}$) on $\Omega = [0, 1]$ with periodic boundary conditions.

Both **Python (`NumPy` / `Matplotlib`)** and **MATLAB / GNU Octave** implementations are provided to demonstrate and verify three foundational analytical properties of structure-preserving wave discretizations:

1. **Second-Order Convergence:** Empirical convergence rate of $O(\Delta x^2, \Delta t^2)$ in the discrete $L^2$ norm.
2. **Structure Preservation (Discrete Energy Conservation):** Long-time conservation of the staggered discrete Poynting-type electromagnetic energy invariant to floating-point machine precision ($\sim 10^{-15}$ relative drift).
3. **Sharp Stability Threshold:** Exact adherence to the Courant–Friedrichs–Lewy (CFL) stability criterion $S = c\Delta t/\Delta x \le 1$, contrasting bounded propagation at $S = 0.99$ with exponential blow-up at $S = 1.01$.

---

## Mathematical Formulation & Discretization

In normalized units ($\varepsilon_0 = \mu_0 = 1$), 1D transverse Maxwell's curl equations in a lossless, non-magnetic dielectric with relative permittivity $\varepsilon_r$ reduce to the coupled first-order hyperbolic system:

$$
\frac{\partial E_z}{\partial t} = \frac{1}{\varepsilon_r}\frac{\partial H_y}{\partial x}, \qquad \frac{\partial H_y}{\partial t} = \frac{\partial E_z}{\partial x}, \qquad x \in [0, 1], \; t > 0.
$$

To eliminate non-physical checkerboard modes and preserve discrete divergence/energy identities, the **Yee scheme** interleaves the electric and magnetic fields in both space and time:
* **Spatial Staggering:** $E_z^n(i) \approx E_z(x_i, n\Delta t)$ is defined at integer nodes $x_i = i\Delta x$, while $H_y^{n+1/2}(i + \tfrac{1}{2}) \approx H_y(x_{i+1/2}, (n+\tfrac{1}{2})\Delta t)$ is defined at cell centers $x_{i+1/2} = (i + \tfrac{1}{2})\Delta x$.
* **Temporal Leapfrog Staggering:** $E_z$ updates at integer time steps $t_n = n\Delta t$, while $H_y$ updates at half-integer steps $t_{n+1/2} = (n + \tfrac{1}{2})\Delta t$.

Replacing derivatives with centered finite differences yields the explicit, second-order accurate update equations:

$$
H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) = H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right) + \frac{\Delta t}{\Delta x}\Big(E_z^n(i+1) - E_z^n(i)\Big),
$$

$$
E_z^{n+1}(i) = E_z^n(i) + \frac{\Delta t}{\varepsilon_r \Delta x}\left(H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) - H_y^{n+1/2}\!\left(i-\tfrac{1}{2}\right)\right).
$$

### Exact Standing-Wave Benchmark
To measure exact discretization error, the scheme is initialized against the analytical standing-wave solution on $[0, 1]$ with wave speed $c = 1/\sqrt{\varepsilon_r}$ and angular frequency $\omega = 2\pi c$:

$$
E_z(x, t) = \sin(2\pi x)\cos(\omega t), \qquad H_y(x, t) = \sqrt{\varepsilon_r}\cos(2\pi x)\sin(\omega t).
$$

---

## Numerical Verification Results

### 1. Second-Order $O(\Delta x^2, \Delta t^2)$ $L^2$-Error Convergence
Holding the Courant number fixed at $S = \frac{c\Delta t}{\Delta x} = 0.5$ ($\varepsilon_r = 2.25$, $c = 2/3$) and integrating to the quarter-period $T = \frac{0.25}{c} = 0.375$ isolates the spatial-temporal phase error across five successively refined meshes:

| Grid Size ($N_x$) | Spatial Step ($\Delta x$) | Discrete $L^2$ Error | Empirical Order |
| :---: | :---: | :---: | :---: |
| 32 | 0.03125 | $1.380828 \times 10^{-3}$ | — |
| 64 | 0.01563 | $3.398235 \times 10^{-4}$ | **2.023** |
| 128 | 0.00781 | $8.429286 \times 10^{-5}$ | **2.011** |
| 256 | 0.00391 | $2.099094 \times 10^{-5}$ | **2.006** |
| 512 | 0.00195 | $5.237489 \times 10^{-6}$ | **2.003** |

### 2. Long-Time Discrete Energy Conservation
While continuous electromagnetic energy $\mathcal{E}(t) = \frac{1}{2}\int_0^1 (\varepsilon_r E_z^2 + H_y^2)\,dx$ is strictly invariant, the staggered Yee scheme preserves the exact discrete quadratic invariant:

$$
\mathcal{E}^n = \frac{\Delta x}{2}\sum_{i=0}^{N_x-1}\left(\varepsilon_r \big(E_z^n(i)\big)^2 + H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right)H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right)\right).
$$

* **Test Parameters:** $N_x = 128$, Courant number $S = 0.8$, final time $T = 100.0$ ($12,800$ time steps).
* **Initial Discrete Energy:** $\mathcal{E}^0 = 0.562283182117$.
* **Maximum Relative Drift:** $\max_n |\mathcal{E}^n - \mathcal{E}^0| / \mathcal{E}^0 = 2.172 \times 10^{-15}$ (pure IEEE 754 double-precision rounding noise, confirming zero numerical dissipation).

### 3. CFL Stability Threshold ($S \le 1$)
By Von Neumann Fourier stability analysis, the discrete dispersion relation $\sin(\omega_{\text{num}}\Delta t / 2) = S\sin(k\Delta x / 2)$ admits real frequencies for all grid wavenumbers if and only if $S \le 1$:
* **Sub-CFL ($S = 0.99$, $T = 3.0$):** Discrete energy remains strictly bounded at $\mathcal{E}^N = 0.562168$.
* **Super-CFL ($S = 1.01$, $T = 3.0$):** High-wavenumber modes amplify exponentially, driving the discrete energy to $\mathcal{E}^N \approx 8.49 \times 10^{12}$.

![Verification Plots](yee_fdtd_verification.png)

---

## Repository Structure & Execution

* `yee_fdtd_1d.py` — Standalone Python solver and plotting script (`NumPy`, `Matplotlib`).
* `yee_fdtd_1d.m` — Equivalent MATLAB and GNU Octave implementation.
* `yee_fdtd_verification.png` — Three-panel diagnostic figure illustrating $L^2$ convergence, discrete energy conservation, and CFL stability.

### Running in Python
```bash
pip install numpy matplotlib
python yee_fdtd_1d.py
```

### Running in MATLAB or GNU Octave
```matlab
run('yee_fdtd_1d.m')
```

---

## References

1. **Yee, K. S. (1966).** Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media. *IEEE Transactions on Antennas and Propagation*, 14(3), 302–307.
2. **Courant, R., Friedrichs, K., & Lewy, H. (1928).** Über die partiellen Differenzengleichungen der mathematischen Physik. *Mathematische Annalen*, 100(1), 32–74. (English translation: *IBM Journal of Research and Development*, 11(2), 215–234, 1967).
3. **Taflove, A., & Hagness, S. C. (2005).** *Computational Electrodynamics: The Finite-Difference Time-Domain Method* (3rd ed.). Artech House.
4. **Monk, P., & Süli, E. (1994).** A convergence analysis of Yee's scheme on nonuniform grids. *SIAM Journal on Numerical Analysis*, 31(2), 393–412.
5. **Bokil, V. A., & Gibson, N. L. (2012).** Analysis of spatial high-order finite difference methods for Maxwell's equations in dispersive media. *IMA Journal of Numerical Analysis*, 32(3), 926–956.
6. **Bokil, V. A., & Gibson, N. L. (2014).** Convergence analysis of Yee schemes for Maxwell's equations in Debye and Lorentz dispersive media. *International Journal of Numerical Analysis and Modeling*, 11(4), 657–687.
7. **Sakkaplangkul, P., & Bokil, V. A. (2021).** Convergence analysis of Yee-FDTD schemes for 3D Maxwell's equations in linear dispersive media. *International Journal of Numerical Analysis and Modeling*, 18(4), 524–568.
8. **Fisher, A., Alvarez, J., & Gibson, N. L. (2020).** Analysis of methods for the Maxwell-random Lorentz model. *Results in Applied Mathematics*, 8, 100098.
9. **Bokil, V. A., Gibson, N. L., Nguyen, S. L., Thomann, E. A., & Waymire, E. C. (2020).** An Euler–Maruyama method for diffusion equations with discontinuous coefficients and a family of interface conditions. *Journal of Computational and Applied Mathematics*, 368, 112545.
10. **Cohen, G. (2002).** *Higher-Order Numerical Methods for Transient Wave Equations*. Springer.
11. **LeVeque, R. J. (2007).** *Finite Difference Methods for Ordinary and Partial Differential Equations: Steady-State and Time-Dependent Problems*. SIAM.
12. **Hiptmair, R. (2002).** Finite elements in computational electromagnetism. *Acta Numerica*, 11, 237–339.
13. **Hairer, E., Lubich, C., & Wanner, G. (2006).** *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations* (2nd ed.). Springer.
