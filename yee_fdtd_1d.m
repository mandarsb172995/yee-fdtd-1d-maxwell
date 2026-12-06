%% 1D Staggered-Grid Yee-FDTD Solver for Maxwell's Equations
% Numerical verification of second-order O(dx^2, dt^2) L2 convergence,
% long-time discrete electromagnetic energy conservation, and the
% Courant-Friedrichs-Lewy (CFL) stability threshold on [0, 1] with
% periodic boundary conditions in a lossless dielectric (eps_r = 2.25).
%
% Compatible with MATLAB and GNU Octave.

clear; clc; close all;

eps_r = 2.25;              % Lossless dielectric (refractive index n = 1.5)
c = 1.0 / sqrt(eps_r);     % Wave speed c = 2/3

%% 1. Second-Order O(dx^2, dt^2) L2 Convergence Study
S_conv = 0.5;
T_conv = 0.25 / c;         % T = 0.375 (quarter wave period)
grid_sizes = [32, 64, 128, 256, 512];
errors = zeros(size(grid_sizes));

fprintf('=== 1. L2 Convergence Study (eps_r = %.2f, Courant S = %.2f, T = %.3f) ===\n', ...
        eps_r, S_conv, T_conv);

for idx = 1:length(grid_sizes)
    Nx = grid_sizes(idx);
    [errors(idx), ~, ~] = run_yee_fdtd(Nx, S_conv, T_conv, eps_r);
    if idx == 1
        fprintf('Nx = %4d | dx = %.5f | L2 Error = %.6e | Order = NaN\n', ...
                Nx, 1/Nx, errors(idx));
    else
        rate = log2(errors(idx-1) / errors(idx));
        fprintf('Nx = %4d | dx = %.5f | L2 Error = %.6e | Order = %.3f\n', ...
                Nx, 1/Nx, errors(idx), rate);
    end
end

%% 2. Long-Time Discrete Energy Conservation (T = 100 time units, S = 0.8)
fprintf('\n=== 2. Long-Time Discrete Energy Conservation (Nx = 128, S = 0.8, T = 100) ===\n');
[~, energies_stable, dt_stable] = run_yee_fdtd(128, 0.8, 100.0, eps_r);
rel_drift = max(abs(energies_stable - energies_stable(1))) / energies_stable(1);
fprintf('Initial Energy = %.12f | Max Relative Drift = %.3e\n', ...
        energies_stable(1), rel_drift);

%% 3. Onset of Instability Beyond CFL Limit (S = 0.99 vs S = 1.01)
fprintf('\n=== 3. CFL Stability Threshold Test (Nx = 128, T = 3.0) ===\n');
[~, energies_sub, ~]   = run_yee_fdtd(128, 0.99, 3.0, eps_r);
[~, energies_super, ~] = run_yee_fdtd(128, 1.01, 3.0, eps_r);
fprintf('S = 0.99 Final Energy   = %.6f (Bounded)\n', energies_sub(end));
fprintf('S = 1.01 Final |Energy| = %.6e (Exponential Blow-up)\n', abs(energies_super(end)));

%% 4. Generate 3-Panel Verification Figure
fig = figure('Position', [100, 100, 1350, 380], 'Color', 'w');

% Panel 1: L2 Convergence
subplot(1, 3, 1);
dxs = 1.0 ./ grid_sizes;
loglog(dxs, errors, 'o-', 'LineWidth', 1.5, 'DisplayName', 'Yee-FDTD L^2 Error'); hold on;
ref = errors(1) * (dxs / dxs(1)).^2;
loglog(dxs, ref, '--', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.3, 'DisplayName', 'O(\Deltax^2) Reference');
xlabel('\Deltax'); ylabel('L^2 Error');
title(sprintf('Second-Order Convergence (\\epsilon_r = %.2f)', eps_r));
grid on; legend('Location', 'northwest');

% Panel 2: Long-Time Energy Conservation
subplot(1, 3, 2);
t_grid = (0:length(energies_stable)-1) * dt_stable;
rel_err_series = abs(energies_stable - energies_stable(1)) / energies_stable(1);
plot(t_grid, rel_err_series, 'Color', [0 0.5 0.5], 'LineWidth', 1.1);
xlabel('Time t'); ylabel('|E^n - E^0| / E^0');
title('Discrete Energy Conservation (S = 0.8)');
grid on;

% Panel 3: CFL Stability vs Blow-up
subplot(1, 3, 3);
semilogy(abs(energies_sub), 'LineWidth', 1.5, 'DisplayName', 'S = 0.99 (Stable)'); hold on;
semilogy(abs(energies_super), 'LineWidth', 1.5, 'DisplayName', 'S = 1.01 (Unstable)');
xlabel('Time Step n'); ylabel('Discrete Energy |E^n| (log scale)');
title('CFL Stability Threshold (S \leq 1)');
grid on; legend('Location', 'northwest');

print(fig, 'yee_fdtd_verification_matlab.png', '-dpng', '-r200');
fprintf('\nSaved verification figure to yee_fdtd_verification_matlab.png\n');

%% Local Solver Function
function [l2_error, energies, dt] = run_yee_fdtd(Nx, courant, T_final, eps_r)
    c = 1.0 / sqrt(eps_r);
    dx = 1.0 / Nx;
    dt = courant * dx / c;
    Nt = round(T_final / dt);
    T_actual = Nt * dt;

    x_E = (0:Nx-1)' * dx;
    x_H = ((0:Nx-1)' + 0.5) * dx;
    omega = 2.0 * pi * c;

    % Exact standing-wave initial fields
    Ez = sin(2.0 * pi * x_E);
    Hy_prev = sqrt(eps_r) * cos(2.0 * pi * x_H) * sin(omega * (-0.5 * dt));

    energies = zeros(Nt, 1);

    for n = 1:Nt
        % Periodic forward spatial difference for H^(n+1/2)
        Ez_right = [Ez(2:end); Ez(1)];
        Hy_next = Hy_prev + (dt / dx) * (Ez_right - Ez);

        % Discrete staggered electromagnetic energy invariant
        energies(n) = 0.5 * dx * sum(eps_r * (Ez.^2) + Hy_next .* Hy_prev);

        % Periodic backward spatial difference for E^(n+1)
        Hy_left = [Hy_next(end); Hy_next(1:end-1)];
        Ez = Ez + (dt / (eps_r * dx)) * (Hy_next - Hy_left);

        Hy_prev = Hy_next;
    end

    Ez_exact = sin(2.0 * pi * x_E) * cos(omega * T_actual);
    l2_error = sqrt(dx * sum((Ez - Ez_exact).^2));
end
