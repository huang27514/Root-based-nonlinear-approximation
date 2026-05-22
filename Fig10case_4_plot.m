%% Iterative whitening with 8 linear constraints + empirical-moment solve
% Constraints enforced each iteration:
% <1,eps>=<x,eps>=<x^2,eps>=<f,eps>=<x f,eps>=<x^2 f,eps>=<f^2,eps>=<x f^2,eps>=0

clear; clc;

% ---------- Load observed 1D signal ----------
load('case_4_data.mat');                 % X: 1×width×1
I = double(X(1,:,1)).';                            % N×1
N = numel(I);

% Coordinates
xgrid = (1:N).';
x     = linspace(-1,1,N).';                        % normalized coord

% ---------- LS baseline (no de-bias) + VOTING: initial f_hat ----------
A_ls   = [ I,  I.*x,  ones(N,1),  x ];
rhs_ls = -I.^2;
theta_ls = A_ls \ rhs_ls;                          % [b0; b1; c0; c1]
b0_ls = theta_ls(1);  b1_ls = theta_ls(2);
c0_ls = theta_ls(3);  c1_ls = theta_ls(4);

b_x_ls = b0_ls + b1_ls*x;
c_x_ls = c0_ls + c1_ls*x;

[f_best_ls_raw, f1_ls, f2_ls, choice_ls_raw] = reconstruct_from_bc(I, b_x_ls, c_x_ls);
[choice_ls, f_hat] = vote_labels(choice_ls_raw, f1_ls, f2_ls, 20, 0.01);  % init \hat f

% >>> Freeze the voted initial reconstruction for later plotting
f_init_vote = f_hat;

% Preview initial table
T_initial = table(xgrid, f1_ls, f2_ls, I, f_hat, choice_ls, ...
    'VariableNames', {'x','f1','f2','I_obs','f_best','label'});
disp('--- Initial (LS + voting) table: first 40 rows ---');
disp(T_initial(1:min(40,height(T_initial)), :));

% ---------- Iteration settings ----------
maxIter     = 50;
tol_q_rel   = 1e-2;     % stop when max|q| < tol_q_rel * MAD(eps0)

fprintf('\n=== Iterative whitening with 8 linear constraints + empirical-moment solve ===\n');

for it = 1:maxIter
    % -------- 1) Residual and 8-constraint whitening (linear) ----------
    eps0 = I - f_hat;

    % Build constraint columns C and choose the same span Z for correction.
    Ccols = [ ...
        ones(N,1), ...          % <1, eps>=0
        x, ...                   % <x, eps>=0
        x.^2, ...                % <x^2, eps>=0
        f_hat, ...               % <f, eps>=0
        x .* f_hat, ...          % <x f, eps>=0
        (x.^2) .* f_hat, ...     % <x^2 f, eps>=0
        f_hat.^2, ...            % <f^2, eps>=0
        x .* (f_hat.^2) ...      % <x f^2, eps>=0
    ];
    Zcols = Ccols;               % 8-dim correction span

    G8   = Ccols.' * Zcols;      % 8x8 normal matrix
    rhs8 = - Ccols.' * eps0;

    alpha = cond_solve(G8, rhs8, 1e-12, 1e10, '8x8');
    qcorr = Zcols * alpha;       % linear correction
    eps   = eps0 + qcorr;

    % stopping criterion based on amplitude of correction relative to residual scale
    res_scale = max(1e-12, median(abs(eps0)));         % robust scale
    amp_q     = max(abs(qcorr));
    small_q   = amp_q < tol_q_rel * res_scale;

    % -------- 2) Empirical moments from (I, eps) ----------
    [mf, mxf, mx2f, mf2, mxf2, mx2f2, mf3, mxf3] = empirical_moments_Ieps(I, x, eps);

    % -------- 3) 4x4 system for (b0,b1,c0,c1) using empirical moments ----------
    S0  = N;  Sx  = sum(x);  Sx2 = sum(x.^2);
    M4  = [ mf,    mxf,   S0,   Sx  ;
            mxf,   mx2f,  Sx,   Sx2 ;
            mf2,   mxf2,  mf,   mxf ;
            mxf2,  mx2f2, mxf,  mx2f];
    rhs4 = -[ mf2; mxf2; mf3; mxf3 ];

    theta4 = cond_solve(M4, rhs4, 1e-10, 1e8, '4x4');
    b0 = theta4(1); b1 = theta4(2); c0 = theta4(3); c1 = theta4(4);

    % -------- 4) Reconstruct + voting for next f_hat ----------
    b_x = b0 + b1*x;  c_x = c0 + c1*x;
    [f_best_raw, f1, f2, choice_raw] = reconstruct_from_bc(I, b_x, c_x);
    [choice_v, f_hat_new] = vote_labels(choice_raw, f1, f2, 20, 0.01); %#ok<ASGLU>

    % Logs
    fprintf(['it=%2d:  |q|_inf=%.3e  (8-constraint whitening)\n' ...
             '       :  b(x)=%.8f%+.8f x ;  c(x)=%.8f%+.8f x\n'], ...
            it, amp_q, b0,b1,c0,c1);

    f_hat = f_hat_new;
    if small_q
        fprintf('Stopping: |q|_inf < %.2g * MAD(resid).\n', tol_q_rel);
        break;
    end
end

% ---------- Final whitening pass w.r.t final f_hat (8 constraints again) ----------
eps0_final = I - f_hat;
Cfinal = [ones(N,1), x, x.^2, f_hat, x.*f_hat, (x.^2).*f_hat, f_hat.^2, x.*(f_hat.^2)];
Zfinal = Cfinal;
Gf   = Cfinal.' * Zfinal;
rhsf = - Cfinal.' * eps0_final;

alphaf = cond_solve(Gf, rhsf, 1e-12, 1e10, '8x8-final');
epsilon_final = eps0_final + Zfinal * alphaf;

% ---------- Report the eight inner products (should be close to 0) ----------
ip = @(u,v) sum(u(:).*v(:));
m0 = ip(ones(N,1),           epsilon_final);
m1 = ip(x,                   epsilon_final);
m2 = ip(x.^2,                epsilon_final);
m3 = ip(f_hat,               epsilon_final);
m4 = ip(x.*f_hat,            epsilon_final);
m5 = ip((x.^2).*f_hat,       epsilon_final);
m6 = ip(f_hat.^2,            epsilon_final);
m7 = ip(x.*(f_hat.^2),       epsilon_final);

fprintf('\nFinal whitening diagnostics (should be ~0):\n');
fprintf('  <1, eps>        = %.3e\n', m0);
fprintf('  <x, eps>        = %.3e\n', m1);
fprintf('  <x^2, eps>      = %.3e\n', m2);
fprintf('  <f, eps>        = %.3e\n', m3);
fprintf('  <x f, eps>      = %.3e\n', m4);
fprintf('  <x^2 f, eps>    = %.3e\n', m5);
fprintf('  <f^2, eps>      = %.3e\n', m6);
fprintf('  <x f^2, eps>    = %.3e\n', m7);

% ---------- Final reconstruction and table ----------
b_x_final = b0 + b1*x;
c_x_final = c0 + c1*x;
[f_final_raw, f1_final, f2_final, choice_final_raw] = reconstruct_from_bc(I, b_x_final, c_x_final);
[choice_final, f_final] = vote_labels(choice_final_raw, f1_final, f2_final, 30, 0.01); %#ok<ASGLU>

T_final = table(xgrid, f1_final, f2_final, I, f_final, choice_final, ...
    'VariableNames', {'x','f1','f2','I_obs','f_best','label'});
disp('--- Final table (first 40 rows) ---');
disp(T_final(1:min(400,height(T_final)), :));

% ---------- Save outputs ----------
writetable(T_initial,'table_initial_ls.csv');
writetable(T_final,  'table_final_whiten8_empirical.csv');
writematrix(epsilon_final,'epsilon_final_whiten8.csv');
fprintf('Saved CSVs: table_initial_ls.csv, table_final_whiten8_empirical.csv, epsilon_final_whiten8.csv\n');

%plot
figure('Color','w','Name','Reconstruction comparison');

subplot(2,1,1);
plot(xgrid, I, 'b-', 'LineWidth',1.1); hold on;


% >>> Initial LS+vote curve (solid blue)
plot(xgrid, f_init_vote, 'k-.', 'LineWidth',1.15);

% Final reconstruction
plot(xgrid, f_final, 'r-', 'LineWidth',1.2);
grid on;
legend('Observed I',  'Initial LS+vote', ...
       'LS+whiten', 'Location','best');
title('Function Noise: Original $\tilde{f}$ vs Reconstructed $f$', ...
      'Interpreter', 'latex');

subplot(2,1,2);
% Error comparison: LS+vote vs Final
plot(xgrid, I - f_init_vote, 'b-', 'LineWidth',1.0); hold on;
plot(xgrid, I - f_final,     'r-', 'LineWidth',1.0);
yline(0,'k:'); grid on;
legend('Error: I - f_{LS+vote}','Error: I - f_{final}','Location','best');
xlabel('index'); ylabel('error');

%% ======================= Local functions =======================

function theta = cond_solve(A, bvec, lam_base, cond_thresh, tag)
% Condition-aware linear solve (direct if well-conditioned, tiny SVD-ridge otherwise).
    if nargin < 5, tag = ''; end %#ok<NASGU>
    cA = cond(A);
    if isfinite(cA) && cA < cond_thresh
        theta = A \ bvec;
    else
        [U,S,V] = svd(A,'econ'); s = diag(S);
        lam = lam_base * (norm(A,'fro')/numel(A))^2;
        y = U' * bvec;
        y = (s ./ (s.^2 + lam)) .* y;
        theta = V * y;
    end
end

function [mf, mxf, mx2f, mf2, mxf2, mx2f2, mf3, mxf3] = empirical_moments_Ieps(I, x, eps)
% Moments of f = I - eps expressed via (I, eps).
    ip = @(u,v) sum(u(:).*v(:));
    one = ones(size(I));

    % tilde-moments
    t_mf    = ip(one, I);
    t_mxf   = ip(x,   I);
    t_mx2f  = ip(x.^2,I);

    t_mf2   = ip(one, I.^2);
    t_mxf2  = ip(x,   I.^2);
    t_mx2f2 = ip(x.^2,I.^2);

    t_mf3   = ip(one, I.^3);
    t_mxf3  = ip(x,   I.^3);

    % cross-terms with eps
    c1        = ip(one,    eps);
    cx        = ip(x,      eps);
    cx2       = ip(x.^2,   eps);

    c_Ieps    = ip(I,         eps);
    c_xIeps   = ip(x.*I,      eps);
    c_x2Ieps  = ip(x.^2.*I,   eps);

    c_eps2    = ip(one,    eps.^2);
    cx_eps2   = ip(x,      eps.^2);
    cx2_eps2  = ip(x.^2,   eps.^2);

    c_I2eps   = ip(I.^2,      eps);
    c_xI2eps  = ip(x.*I.^2,   eps);

    c_Ieps2   = ip(I,         eps.^2);
    c_xIeps2  = ip(x.*I,      eps.^2);

    c_eps3    = ip(one,    eps.^3);
    cx_eps3   = ip(x,      eps.^3);

    % empirical moments (these equal <f^p,·> with f = I - eps)
    mf    = t_mf    - c1;
    mxf   = t_mxf   - cx;
    mx2f  = t_mx2f  - cx2;

    mf2   = t_mf2   - 2*c_Ieps   + c_eps2;
    mxf2  = t_mxf2  - 2*c_xIeps  + cx_eps2;
    mx2f2 = t_mx2f2 - 2*c_x2Ieps + cx2_eps2;

    mf3   = t_mf3   - 3*c_I2eps  + 3*c_Ieps2  - c_eps3;
    mxf3  = t_mxf3  - 3*c_xI2eps + 3*c_xIeps2 - cx_eps3;
end

function [f_best, f1, f2, choice] = reconstruct_from_bc(I, b_x, c_x)
% Roots of y^2 + b(x) y + c(x) = 0; pick nearest to I.
    b_x = b_x(:); c_x = c_x(:); I = I(:);
    D  = b_x.^2 - 4*c_x;
    sD = sqrt(complex(D,0));
    f1 = (-b_x + sD)/2;
    f2 = (-b_x - sD)/2;
    f1 = real(f1); f2 = real(f2);
    d1 = abs(I - f1);
    d2 = abs(I - f2);
    choice = ones(size(I));
    choice(d2 < d1) = 2;
    f_best = f1;
    f_best(choice==2) = f2(choice==2);
end

function [choice, f_best] = vote_labels(choice0, f1, f2, window_size, frac_tol)
% Sliding-window majority voting (ties keep previous). Iterate until <frac_tol changes.
    N = numel(choice0);
    choice = choice0(:);
    f_best = f1; f_best(choice==2) = f2(choice==2);

    pad = floor(window_size/2);
    changed = true; it = 0;
    while changed
        prev = choice;
        for i = 1:N
            L = max(1, i-pad); R = min(N, i+pad);
            win = prev(L:R);
            n1 = sum(win==1); n2 = sum(win==2);
            if n1 > n2,      choice(i) = 1;
            elseif n2 > n1,  choice(i) = 2;
            else             choice(i) = prev(i);
            end
        end
        f_best = f1; f_best(choice==2) = f2(choice==2);

        it = it + 1; num_changed = sum(prev ~= choice);
        fprintf('Voting pass %d: %d / %d labels changed\n', it, num_changed, N);
        changed = num_changed > frac_tol * N;
    end
end
