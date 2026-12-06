# 1D Staggered-Grid Yee-FDTD Solver for Maxwell's Equations

Numerical verification of the second-order staggered-grid **Yee Finite-Difference Time-Domain (FDTD)** scheme for 1D electromagnetic wave propagation in a lossless, homogeneous dielectric medium ($\varepsilon_r = 2.25$, $\mu_r = 1$, $c = 1/\sqrt{\varepsilon_r}$) with periodic boundary conditions on $[0, 1]$.

## Governing Equations & Discretization

$$\frac{\partial E_z}{\partial t} = \frac{1}{\varepsilon_r}\frac{\partial H_y}{\partial x}, \qquad \frac{\partial H_y}{\partial t} = \frac{\partial E_z}{\partial x}$$

Using staggered spatial grids $x_i = i\Delta x$ for $E_z^n(i)$ and $x_{i+1/2} = (i+\tfrac{1}{2})\Delta x$ for $H_y^{n+1/2}(i+\tfrac{1}{2})$:

$$H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) = H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right) + \frac{\Delta t}{\Delta x}\Big(E_z^n(i+1) - E_z^n(i)\Big)$$

$$E_z^{n+1}(i) = E_z^n(i) + \frac{\Delta t}{\varepsilon_r \Delta x}\left(H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right) - H_y^{n+1/2}\!\left(i-\tfrac{1}{2}\right)\right)$$

## Numerical Verification Results

1. **Second-Order $O(\Delta x^2, \Delta t^2)$ Convergence in $L^2$:** Verified against the exact standing-wave solution $E_z(x,t) = \sin(2\pi x)\cos(\omega t)$ at Courant number $S = c\Delta t/\Delta x = 0.5$.
2. **Long-Time Discrete Energy Conservation:** Under the CFL condition $S \le 1$, the staggered discrete energy invariant
   $$\mathcal{E}^n = \frac{\Delta x}{2}\sum_{i=0}^{N_x-1}\left(\varepsilon_r \big(E_z^n(i)\big)^2 + H_y^{n+1/2}\!\left(i+\tfrac{1}{2}\right)H_y^{n-1/2}\!\left(i+\tfrac{1}{2}\right)\right)$$
   is conserved to machine precision ($\sim 10^{-15}$ relative drift) over $T = 100$ time units ($>12,000$ time steps).
3. **Courant–Friedrichs–Lewy (CFL) Stability Threshold:** Solutions remain bounded for $S = 0.99$ and exhibit immediate exponential blow-up for $S = 1.01$.

## How to Run

```bash
pip install numpy matplotlib
python yee_fdtd_1d.py
