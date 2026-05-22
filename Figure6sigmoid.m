%% Combined curves: err0, err1, err2 (fixed) + err_f (deg-1 select) + err_f2 (deg-2 select)
clear; clc; close all;

% ---------- Gauss–Legendre nodes & weights on [-1,1] ----------
Nquad = 1000;
[x_leg, w_leg] = legendre_points(Nquad, -1, 1);  % helper at end
[x, idx] = sort(x_leg); 
w = w_leg(idx).';
x = x(:); w = w(:);
Ws   = sqrt(w);
wMult= @(A) bsxfun(@times, A, Ws);               % W^{1/2} * A
wDiv = @(A) bsxfun(@rdivide, A, Ws);             % W^{-1/2} * A
L2err= @(r) sqrt(sum(w .* (r.^2)) / sum(w));     % weighted L^2 on [-1,1]

% ---------- Targets ----------
f_vals  =  1 ./ (1 + exp(-60*x)); % smoothed step
%f_vals  = sin(10*pi*x);
%f_vals  = sin(x) + 2*x.^2 -3;
%f_vals  = double(x >= 0) + 1;
f2_vals = f_vals.^2;

% ---------- Settings ----------
ntermsmax = 30;
tau       = 1e-10;                                 % threshold for selected basis

% ---------- Storage for fixed dictionaries ----------
err0 = zeros(1, ntermsmax);   K0 = zeros(1, ntermsmax);   % V0 -> fit f
err1 = zeros(1, ntermsmax);   K1 = zeros(1, ntermsmax);   % V1 -> fit f
err2 = zeros(1, ntermsmax);   K2 = zeros(1, ntermsmax);   % V2 -> fit f^2

% ---------- Storage for selected dictionaries ----------
err_f    = nan(1, ntermsmax);   Ksel1 = zeros(1, ntermsmax);  % Degree-1 select (fit f)
err_f2   = nan(1, ntermsmax);   Ksel2 = zeros(1, ntermsmax);  % Degree-2 select (fit f^2)

% ---------- Part A: fixed dictionaries (err0, err1, err2) ----------
for n = 1:ntermsmax
    % Degree 0: V0 = [1, x, ..., x^n], fit f
    V0 = zeros(numel(x), n+1);
    for i = 0:n, V0(:,i+1) = x.^i; end
    [Q0,R0]   = qr(wMult(V0), 'econ');
    coeffs0   = R0 \ (Q0' * (Ws .* f_vals));
    f_approx0 = V0 * coeffs0;
    err0(n)   = L2err(f_vals - f_approx0);
    K0(n)     = size(V0,2);                      % = n+1

    % Degree 1: V1 = [1..x^n, x f .. x^n f], fit f
    V1 = zeros(numel(x), (n+1) + n);
    col = 1;
    for i = 0:n, V1(:,col) = x.^i;     col = col+1; end
    for i = 1:n, V1(:,col) = (x.^i).*f_vals; col = col+1; end
    [Q1,R1]   = qr(wMult(V1), 'econ');
    coeffs1   = R1 \ (Q1' * (Ws .* f_vals));
    f_approx1 = V1 * coeffs1;
    err1(n)   = L2err(f_vals - f_approx1);
    K1(n)     = size(V1,2);                      % = 2n+1

    % Degree 2: V2 = [1..x^n, 1..x^n f, x f^2 .. x^n f^2], fit f^2
    V2 = zeros(numel(x), 2*(n+1) + n);
    col = 1;
    for i = 0:n, V2(:,col) = x.^i;            col = col+1; end
    for i = 0:n, V2(:,col) = (x.^i).*f_vals;  col = col+1; end
    for i = 1:n, V2(:,col) = (x.^i).*f2_vals; col = col+1; end
    [Q2,R2]   = qr(wMult(V2), 'econ');
    coeffs2   = R2 \ (Q2' * (Ws .* f2_vals));
    f2_approx2= V2 * coeffs2;
    err2(n)   = L2err(f2_vals - f2_approx2);
    K2(n)     = size(V2,2);                      % = 3n+2
end


% ---------- Part B1: Degree-1 selected (fit f) with C1 = [q, q.*f|drop const·f] ----------
for n = 1:ntermsmax
    % A = [1, x, ..., x^(2n)], weighted-normalize columns
    A = zeros(numel(x), 2*n+1);
    for k = 0:2*n, A(:,k+1) = x.^k; end
    for j = 1:size(A,2)
        nj = norm(Ws .* A(:,j)); if nj < eps, nj = 1; end
        A(:,j) = A(:,j) / nj;
    end

    % Economy QR of W^{1/2}A; q = W^{-1/2}Q_A (columns weighted-orthonormal)
    [QAw, ~] = qr(wMult(A), 'econ');
    q = wDiv(QAw);                                  % N x (2n+1)

    % B = q .* f (drop the constant·f column), weighted-normalize
    B = bsxfun(@times, q, f_vals);                  % N x (2n+1)
    for j = 1:size(B,2)
        nj = norm(Ws .* B(:,j)); if nj < eps, nj = 1; end
        B(:,j) = B(:,j) / nj;
    end
    B = B(:,2:end);                                 % remove constant·f

    % Rank C1 = [q, B] with pivoted economy QR; keep columns by threshold tau
    C1 = [q, B];                                    % N x (4n+1)
    WC = wMult(C1);
    try
        [~, R_C, pC] = qr(WC, 'econ', 'vector');    % newer MATLAB
    catch
        [~, R_C, E_C] = qr(WC, 'econ');             % fallback
        [~, pC] = max(E_C, [], 1); pC = pC(:).';
    end
    diagC      = abs(diag(R_C));
    diagC_rel  = diagC / max(diagC + eps);
    keep_pivot = find(diagC_rel >= tau);            % indices in pivot order
    kept_cols  = pC(keep_pivot);                    % original indices in C1

    Ksel1(n) = numel(kept_cols);

    % Fit ONLY to f using selected columns
    if isempty(kept_cols)
        err_f(n) = L2err(f_vals);
    else
        Phi_sel = C1(:, kept_cols);
        Aw  = wMult(Phi_sel);
        wy  = Ws .* f_vals;
        [Q,R] = qr(Aw, 'econ'); rhs = Q' * wy;
        if rcond(R) < 1e-12
            lam = 1e-10 * (norm(Aw,'fro')/max(1,size(Aw,2)))^2;
            c = (Aw.'*Aw + lam*eye(size(Aw,2))) \ (Aw.'*wy);
        else
            c = R \ rhs;
        end
        yhat    = Phi_sel * c;
        err_f(n)= L2err(f_vals - yhat);
    end
end

% ---------- Part B2: Degree-2 selected (fit f^2) with D = [q, q.*f, q.*f^2|drop const·f^2] ----------
for n = 1:ntermsmax
    % A = [1, x, ..., x^(2n)], weighted-normalize
    A = zeros(numel(x), 2*n+1);
    for k = 0:2*n, A(:,k+1) = x.^k; end
    for j = 1:size(A,2)
        nj = norm(Ws .* A(:,j)); if nj < eps, nj = 1; end
        A(:,j) = A(:,j) / nj;
    end

    % q from economy QR of W^{1/2}A
    [QAw, ~] = qr(wMult(A), 'econ');
    q = wDiv(QAw);                                  % N x (2n+1)

    % B = q .* f  (keep all B columns here)
    B = bsxfun(@times, q, f_vals);
    for j = 1:size(B,2)
        nj = norm(Ws .* B(:,j)); if nj < eps, nj = 1; end
        B(:,j) = B(:,j) / nj;
    end

    % C = q .* f^2  (drop constant·f^2), normalize
    C = bsxfun(@times, q, f2_vals);                 % N x (2n+1)
    for j = 1:size(C,2)
        nj = norm(Ws .* C(:,j)); if nj < eps, nj = 1; end
        C(:,j) = C(:,j) / nj;
    end
    C = C(:, 2:end);                                % remove constant·f^2

    % Rank D = [q, B, C] with pivoted economy QR; keep by threshold tau
    D  = [q, B, C];                                 % N x ( (2n+1) + (2n+1) + (2n) ) = N x (6n+2)
    WD = wMult(D);
    try
        [~, R_D, pD] = qr(WD, 'econ', 'vector');
    catch
        [~, R_D, E_D] = qr(WD, 'econ');
        [~, pD] = max(E_D, [], 1); pD = pD(:).';
    end
    diagD      = abs(diag(R_D));
    diagD_rel  = diagD / max(diagD + eps);
    keep_pivot = find(diagD_rel >= tau);
    kept_cols2 = pD(keep_pivot);

    Ksel2(n) = numel(kept_cols2);

    % Fit ONLY to f^2 using selected columns
    if isempty(kept_cols2)
        err_f2(n) = L2err(f2_vals);
    else
        Phi_sel2 = D(:, kept_cols2);
        Aw2 = wMult(Phi_sel2);
        wy2 = Ws .* f2_vals;
        [Q,R] = qr(Aw2, 'econ'); rhs = Q' * wy2;
        if rcond(R) < 1e-12
            lam = 1e-10 * (norm(Aw2,'fro')/max(1,size(Aw2,2)))^2;
            c2 = (Aw2.'*Aw2 + lam*eye(size(Aw2,2))) \ (Aw2.'*wy2);
        else
            c2 = R \ rhs;
        end
        yhat2    = Phi_sel2 * c2;
        err_f2(n)= L2err(f2_vals - yhat2);
    end
end
err0 = zeros(1, 25);   K0 = zeros(1, 25);   % V0 -> fit f
for n = 1:25
    % Degree 0: V0 = [1, x, ..., x^n], fit f
    V0 = zeros(numel(x), n+1);
    for i = 0:n, V0(:,i+1) = x.^i; end
    [Q0,R0]   = qr(wMult(V0), 'econ');
    coeffs0   = R0 \ (Q0' * (Ws .* f_vals));
    f_approx0 = V0 * coeffs0;
    err0(n)   = L2err(f_vals - f_approx0);
    K0(n)     = size(V0,2); 
end
% ---------- Pack curves as (K, err) vs #basis used ----------
% Fixed dictionaries
[K0s, i0] = sort(K0);  E0s = err0(i0);                 % poly only (fit f)
[K1s, i1] = sort(K1);  E1s = err1(i1);                 % poly + x^k f (fit f)
[K2s, i2] = sort(K2);  E2s = err2(i2);                 % poly + x^k f + x^k f^2 (fit f^2)

% Degree-1 selected (fit f): dedupe same-K by taking MIN error
[K1sel, o1] = sort(Ksel1);      E1sel = err_f(o1);
[Ku1, ~, ic1] = unique(K1sel, 'stable');   Ef1_min = accumarray(ic1, E1sel, [], @min);

% Degree-2 selected (fit f^2): dedupe same-K by taking MIN error
[K2sel, o2] = sort(Ksel2);      E2sel = err_f2(o2);
[Ku2, ~, ic2] = unique(K2sel, 'stable');   Ef2_min = accumarray(ic2, E2sel, [], @min);
%
nmax = 180;
Err  = zeros(1, nmax+1);
K    = zeros(1, nmax+1);                      % model size K = n+1

for n = 0:nmax
    % Build monomial basis V0 = [1, x, x^2, ..., x^n]
    V0 = zeros(numel(x), n+1);
    V0(:,1) = 1;
    for j = 1:n
        V0(:,j+1) = x.^j;
    end

    % Weighted least squares via QR: min || W^{1/2}(V0*c - f) ||_2
    [Q,R]   = qr(wMult(V0), 'econ');
    coeffs  = R \ (Q' * (Ws .* f_vals));
    f_hat   = V0 * coeffs;

    % Weighted L2 error and model size
    Err(n+1) = L2err(f_vals - f_hat);
    K(n+1)   = size(V0,2);                    % = n+1
end
% ---------- Plot: error vs number of basis used ----------
%figure('Name','Weighted L^2 error vs #basis used'); set(gcf,'Color','w');
%semilogy(K, Err, 'o-', 'LineWidth', 2); hold on;           % f target
%semilogy(K1s, E1s, 's-', 'LineWidth', 2);                    % f target
%semilogy(K2s, E2s, 'd-', 'LineWidth', 2);                    % f^2 target
%semilogy(Ku1, Ef1_min, '^-', 'LineWidth', 2);                % deg-1 select -> f
%semilogy(Ku2, Ef2_min, 'v-', 'LineWidth', 2);                % deg-2 select -> f^2
%grid on; xlabel('# basis functions used');
%ylabel('Weighted L^2 error');
%legend('Poly only (fit f)', ...
       %'Poly + x^k f (fit f)', ...
       %'Poly + x^k f + x^k f^2 (fit f^2)', ...
       %'Selected [q, q·f] (fit f)', ...
       %'Selected [q, q·f, q·f^2] (fit f^2)', ...
       %'Location','best');
%title(sprintf('Errors vs basis size (\\tau = %.1e, N_{quad}=%d)', tau, Nquad));
% ---------- Plot: error vs number of basis used (semilogy, K <= 20) ----------
Kmax = 25;
ysafe = @(e) max(e, 1e-300);   % avoid log(0)

mask0  = (8<=K0s  <= Kmax);
mask1  = (8<=K1s  <= Kmax);
mask2  = (8<=K2s  <= Kmax);
masku1 = (8<=Ku1  <= Kmax);
masku2 = (8<=Ku2  <= Kmax);

figure('Name','Weighted L^2 error vs #basis used (K <= 20, semilogy)');
set(gcf,'Color','w'); hold on; h = []; leg = {};

if any(mask0)
    h(end+1) = semilogy(K0s(mask0),  ysafe(E0s(mask0)),  'o-','LineWidth',2);
    leg{end+1} = 'Poly only';
end
if any(mask1)
    h(end+1) = semilogy(K1s(mask1),  ysafe(E1s(mask1)),  's-','LineWidth',2);
    leg{end+1} = 'Poly + x^k f';
end
if any(mask2)
    h(end+1) = semilogy(K2s(mask2),  ysafe(E2s(mask2)),  'd-','LineWidth',2);
    leg{end+1} = 'Poly + x^k f + x^k f^2';
end
if any(masku1)
    h(end+1) = semilogy(Ku1(masku1), ysafe(Ef1_min(masku1)), '^-','LineWidth',2);
    leg{end+1} = 'Selected [q, q·f]';
end
if any(masku2)
    h(end+1) = semilogy(Ku2(masku2), ysafe(Ef2_min(masku2)), 'v-','LineWidth',2);
    leg{end+1} = 'Selected [q, q·f, q·f^2]';
end

grid on; xlabel('# basis functions used'); ylabel('Weighted L^2 error (log)');
xlim([8 Kmax]);
if ~isempty(h), legend(h, leg, 'Location','best'); end
title(sprintf('Errors vs basis size ', Kmax, tau, Nquad));

% ---- Force log y-axis from 1e-12 to 1 ----
ylower = 1e-12; 
yupper = 1;

ax = gca;
ax.YScale = 'log';
ax.YLim   = [ylower, yupper];
ax.YTick  = 10.^(-12:0);          % ticks at 1e-12, 1e-11, ..., 1
ax.YMinorGrid = 'on';
grid on
