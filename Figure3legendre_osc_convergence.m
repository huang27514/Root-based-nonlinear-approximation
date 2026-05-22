clc; clear;

f = @(x) sin(10*pi*x);
x = linspace(-1,1,1000).';           % Column vector
fx = f(x);                           % 1000 x 1

N_list = [10, 30];
colors = {'r', 'm'};
labels = {'N = 10', 'N = 30'};

figure('Color', 'w'); hold on;
plot(x, fx, 'k', 'LineWidth', 2, 'DisplayName', 'Original function');

for idx = 1:length(N_list)
    N = N_list(idx);
    B = zeros(length(x), N+1);       % 1000 x (N+1)

    % Compute Legendre polynomials (rows: samples, cols: P_n(x))
    B(:,1) = 1;
    if N >= 1
        B(:,2) = x;
    end
    for n = 2:N
        B(:,n+1) = ((2*n-1)*x.*B(:,n) - (n-1)*B(:,n-1)) / n;
    end

    % Solve least squares: fx ≈ B * c
    c = B \ fx;

    % Reconstruct approximation
    f_approx = B * c;
    plot(x, f_approx, colors{idx}, 'LineWidth', 1.8, 'DisplayName', labels{idx});
end

legend('Location','northeast');
xlabel('x'); ylabel('f(x)');
title('Legendre Approximation via Least Squares (Discrete)');
grid on;
%%
clc; clear;

f = @(x) sin(10*pi*x);
x = linspace(-1,1,1000).';     % Column vector
fx = f(x);                     % True function values

N_max = 70;
N_vals = 1:N_max;
errors = zeros(size(N_vals));

for idx = 1:length(N_vals)
    N = N_vals(idx);
    B = zeros(length(x), N+1);   % Basis matrix

    % Compute Legendre polynomials
    B(:,1) = 1;
    if N >= 1
        B(:,2) = x;
    end
    for n = 2:N
        B(:,n+1) = ((2*n-1)*x.*B(:,n) - (n-1)*B(:,n-1)) / n;
    end

    % Least squares solution
    c = B \ fx;
    f_approx = B * c;

    % Discrete L² error (normalized)
    errors(idx) = sqrt(trapz(x, (fx - f_approx).^2));  % Approximate L² norm
end

% Plot
figure('Color','w');
semilogy(N_vals, errors, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
xlabel('Polynomial Degree N');
ylabel('L^2 Error (approx.)');
title('L^2 Convergence of Least-Squares Legendre Approximation');
legend('Degree-0 (Legendre)')
grid on;

