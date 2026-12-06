import numpy as np
import matplotlib.pyplot as plt


def run_yee_fdtd(Nx: int, courant: float = 0.5, T_final: float = 0.75, eps_r: float = 2.25):
    """
    1D staggered-grid Yee-FDTD solver for Maxwell's equations on [0, 1]
    with periodic boundary conditions in a lossless homogeneous dielectric
    with relative permittivity eps_r (wave speed c = 1 / sqrt(eps_r)).

    Governing system:
        dEz/dt = (1 / eps_r) * dHy/dx
        dHy/dt = dEz/dx
    """
    c = 1.0 / np.sqrt(eps_r)
    dx = 1.0 / Nx
    dt = courant * dx / c
    Nt = int(round(T_final / dt))
    T_actual = Nt * dt

    x_E = np.arange(Nx) * dx
    x_H = (np.arange(Nx) + 0.5) * dx
    omega = 2.0 * np.pi * c

    # Exact standing wave solution in dielectric:
    # Ez(x, t) = sin(2*pi*x)*cos(omega*t)
    # Hy(x, t) = (1/sqrt(eps_r))*cos(2*pi*x)*sin(omega*t)
    # Note: H is staggered at (i + 1/2)*dx and t = (n - 1/2)*dt
    Ez = np.sin(2.0 * np.pi * x_E)
    Hy_prev = (1.0 / np.sqrt(eps_r)) * np.cos(2.0 * np.pi * x_H) * np.sin(omega * (-0.5 * dt))

    energies = np.empty(Nt)

    for n in range(Nt):
        # Update H^(n+1/2) using forward spatial difference: (Ez[i+1] - Ez[i]) / dx
        Hy_next = Hy_prev + (dt / dx) * (np.roll(Ez, -1) - Ez)

        # Discrete staggered electromagnetic energy invariant:
        # E^n = (dx / 2) * sum( eps_r * (Ez^n)^2 + Hy^(n+1/2) * Hy^(n-1/2) )
        energies[n] = 0.5 * dx * np.sum(eps_r * (Ez**2) + Hy_next * Hy_prev)

        # Update E^(n+1) using backward spatial difference: (Hy[i+1/2] - Hy[i-1/2]) / dx
        Ez = Ez + (dt / (eps_r * dx)) * (Hy_next - np.roll(Hy_next, 1))
        Hy_prev = Hy_next

    Ez_exact = np.sin(2.0 * np.pi * x_E) * np.cos(omega * T_actual)
    l2_error = np.sqrt(dx * np.sum((Ez - Ez_exact) ** 2))
    return l2_error, energies, dt


def main():
    eps_r = 2.25  # Lossless dielectric (refractive index n = 1.5, wave speed c = 2/3)
    c = 1.0 / np.sqrt(eps_r)

    # 1. Second-Order O(dx^2, dt^2) L2 Convergence Study
    # Using S = 0.5 and T_final = 0.75 (= 0.5 / c, a half-period where |cos(omega*T)| = 1)
    # ensures Nt = Nx is an exact integer for all grids and isolates O(dx^2, dt^2) accuracy.
    S_conv = 0.5
    T_conv = 0.5 / c
    print(f"=== 1. L2 Convergence Study (eps_r = {eps_r}, Courant S = {S_conv}, T = {T_conv}) ===")
    grid_sizes = [32, 64, 128, 256, 512]
    errors = []
    for Nx in grid_sizes:
        err, _, _ = run_yee_fdtd(Nx, courant=S_conv, T_final=T_conv, eps_r=eps_r)
        errors.append(err)

    for i, Nx in enumerate(grid_sizes):
        rate = np.log2(errors[i - 1] / errors[i]) if i > 0 else float("nan")
        print(f"Nx = {Nx:4d} | dx = {1/Nx:.5f} | L2 Error = {errors[i]:.6e} | Order = {rate:.3f}")

    # 2. Long-Time Discrete Energy Conservation (T = 100 time units, S = 0.8)
    print("\n=== 2. Long-Time Discrete Energy Conservation (Nx = 128, S = 0.8, T = 100) ===")
    _, energies_stable, dt_stable = run_yee_fdtd(128, courant=0.8, T_final=100.0, eps_r=eps_r)
    rel_drift = np.max(np.abs(energies_stable - energies_stable[0])) / energies_stable[0]
    print(f"Initial Energy = {energies_stable[0]:.12f} | Max Relative Drift = {rel_drift:.3e}")

    # 3. Onset of Instability Beyond CFL Limit (S = 0.99 vs S = 1.01)
    print("\n=== 3. CFL Stability Threshold Test (Nx = 128, T = 3.0) ===")
    _, energies_sub, _ = run_yee_fdtd(128, courant=0.99, T_final=3.0, eps_r=eps_r)
    _, energies_super, _ = run_yee_fdtd(128, courant=1.01, T_final=3.0, eps_r=eps_r)
    print(f"S = 0.99 Final Energy = {energies_sub[-1]:.6f} (Bounded)")
    print(f"S = 1.01 Final |Energy| = {abs(energies_super[-1]):.6e} (Exponential Blow-up)")

    # Generate 3-panel verification figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # Panel 1: L2 Convergence
    dxs = [1.0 / n for n in grid_sizes]
    axes[0].loglog(dxs, errors, "o-", label="Yee-FDTD $L^2$ Error")
    ref = [errors[0] * (dx / dxs[0]) ** 2 for dx in dxs]
    axes[0].loglog(dxs, ref, "--", color="gray", label="$O(\\Delta x^2)$ Reference")
    axes[0].set_xlabel("$\\Delta x$")
    axes[0].set_ylabel("$L^2$ Error")
    axes[0].set_title(f"Second-Order Convergence ($\\varepsilon_r = {eps_r}$)")
    axes[0].grid(True, which="both", linestyle=":", alpha=0.6)
    axes[0].legend()

    # Panel 2: Long-Time Energy Conservation
    t_grid = np.arange(len(energies_stable)) * dt_stable
    rel_err_series = np.abs(energies_stable - energies_stable[0]) / energies_stable[0]
    axes[1].plot(t_grid, rel_err_series, color="teal")
    axes[1].set_xlabel("Time $t$")
    axes[1].set_ylabel("$|\\mathcal{E}^n - \\mathcal{E}^0| / \\mathcal{E}^0$")
    axes[1].set_title("Discrete Energy Conservation ($S = 0.8$)")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    # Panel 3: CFL Stability vs Blow-up
    axes[2].semilogy(np.abs(energies_sub), label="$S = 0.99$ (Stable)")
    axes[2].semilogy(np.abs(energies_super), label="$S = 1.01$ (Unstable)")
    axes[2].set_xlabel("Time Step $n$")
    axes[2].set_ylabel("Discrete Energy $|\\mathcal{E}^n|$ (log scale)")
    axes[2].set_title("CFL Stability Threshold ($S \\leq 1$)")
    axes[2].grid(True, which="both", linestyle=":", alpha=0.6)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("yee_fdtd_verification.png", dpi=200)
    print("\nSaved verification figure to yee_fdtd_verification.png")


if __name__ == "__main__":
    main()
