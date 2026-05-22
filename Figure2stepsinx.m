%% Gauss–Legendre least-squares on [-1,1] (fixed)
clear; clc; close all;

% ---------- Gauss–Legendre nodes & weights ----------
Nquad = 1000;                         % number of quadrature points
[x_leg, w_leg] = legendre_points(Nquad, -1, 1);
[x_leg, idx] = sort(x_leg);           % sort nodes
w_leg = w_leg(idx);

x = x_leg; 
w = w_leg(:);                         % ensure column
Ws = sqrt(w);                         % Nx1
wMult = @(A) bsxfun(@times, A, Ws);   % safe weighting

%f_vals  = double(x >= 0) + 1;         % f(x)=1 (x<0), 2 (x>=0)

f_vals = (2*(x >= 0) - 1) .* sin(x);
%f_vals  = sin(10*pi*x);
f2_vals = f_vals.^2;                  % f^2(x)=1 (x<0), 4 (x>=0)
ntermsmax = 30;
% Weighted L2 error helper (approximates ∫ r^2 / |I| )
wsum = sum(w);                        % = length of interval (=2)
L2err = @(r) sqrt(sum(w .* (r.^2)) / wsum);

% ---- Fair comparison: error vs number of basis functions M ----
% Use odd M so Degree-1 / Degree-2 have M = 2n+1 exactly
M_list = 3:2:(2*ntermsmax + 1);

err0M = zeros(size(M_list));   % Degree 0 (fit f)
err1M = zeros(size(M_list));   % Degree 1 (fit f)
err2M = zeros(size(M_list));   % Degree 2 (fit f^2)

for k = 1:numel(M_list)
    M = M_list(k);

    % ----- Degree 0: poly only with exactly M columns (degrees 0..M-1)
    n0 = M - 1;
    V0 = zeros(length(x), M);
    for i = 0:n0, V0(:, i+1) = x.^i; end
    [Q0, R0] = qr(wMult(V0), 0);
    c0 = R0 \ (Q0' * (Ws .* f_vals));
    err0M(k) = L2err(f_vals - V0 * c0);

    % ----- Degree 1: (poly 0..n1) ∪ (x^i f, i=1..n1), with M = 2n1+1
    n1 = (M - 1) / 2;
    V1 = zeros(length(x), M);
    col = 1;
    for i = 0:n1, V1(:, col) = x.^i; col = col + 1; end
    for i = 1:n1, V1(:, col) = (x.^i) .* f_vals; col = col + 1; end
    [Q1, R1] = qr(wMult(V1), 0);
    c1 = R1 \ (Q1' * (Ws .* f_vals));
    err1M(k) = L2err(f_vals - V1 * c1);

    % ----- Degree 2: fit f^2 with the same M
    % Nontrivial: exclude the constant f column; Trivial: include it.
    n2 = (M - 1) / 2;
    V2 = zeros(length(x), M);
    col = 1;
    for i = 0:n2, V2(:, col) = x.^i; col = col + 1; end
    for i = 0:n2, V2(:, col) = (x.^i) .* f_vals; col = col + 1; end
    [Q2, R2] = qr(wMult(V2), 0);
    c2 = R2 \ (Q2' * (Ws .* f2_vals));
    err2M(k) = L2err(f2_vals - V2 * c2);
end
a = 1:20;
figure; set(gcf, 'Color', 'w');
semilogy(M_list(a), err0M(a), 'o-', 'LineWidth', 2); hold on;
semilogy(M_list(a), err1M(a), 's-', 'LineWidth', 2);
semilogy(M_list(a), err2M(a), 'd-', 'LineWidth', 2);
xlabel('Number of variables');
ylabel('Weighted L^2 Error (Gauss–Legendre)');
legend('Degree 0: Poly only', ...
       'Degree 1: + x^k f(x)', ...
       'Degree 2: + x^k f(x)', ...
       'Location', 'best');
title('Least Squares Error vs Model Size');
grid on;
