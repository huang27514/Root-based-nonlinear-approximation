%% Degree-2 method with moment de-biasing (degree-1 coefficients) + voting
%  b(x)=b0+b1 x,  c(x)=c0+c1 x
%  - LS estimate (b0,b1,c0,c1) from I.^2 + b(x)I + c(x) ≈ 0
%  - Robust sigma^2 from first-differences, de-bias moments, solve 4x4
%  - Reconstruct via nearest-root selection
%  - Sliding-window majority voting to stabilize labels
%  - NEW: print tables (f1, f2, I_obs, f_best, label) for initial (LS) and de-biased cases
clear; clc;
% ---- Load one-frame 1D signal ----
load('case_3_data.mat');          % X: 1×width×1
I = double(X(1,:,1)); I = I(:);             % N×1 observed row
N = numel(I);
xgrid = 1:N;
x = linspace(-1,1,N).';                     % normalized coord (conditioning)
% A) Degree-1 LS for b(x), c(x)
% Solve:  I.^2 + (b0+b1 x) I + (c0+c1 x) ≈ 0
A = [ I,  I.*x,  ones(N,1),  x ];
rhs = -I.^2;
theta_ls = A \ rhs;                         % [b0; b1; c0; c1]
b0 = theta_ls(1);  b1 = theta_ls(2);
c0 = theta_ls(3);  c1 = theta_ls(4);
b_x_ls = b0 + b1*x;
c_x_ls = c0 + c1*x;
sigma2_hat = 150^2;
% C) Moment de-biasing for degree-1 (solve 4×4 system)
S0   = N;                 % Σ 1
Sx   = sum(x);            % Σ x
Sx2  = sum(x.^2);         % Σ x^2

mf_t     = sum(I);
mxf_t    = sum(x.*I);
mxxf_t   = sum((x.^2).*I);
mf2_t    = sum(I.^2);
mxf2_t   = sum(x.*(I.^2));
mxxf2_t  = sum((x.^2).*(I.^2));
mf3_t    = sum(I.^3);
mxf3_t   = sum(x.*(I.^3));

% de-bias with sigma2_hat
mf      = mf_t;
mxf     = mxf_t;
mxxf    = mxxf_t;
mf2     = mf2_t   - sigma2_hat*S0;
mxf2    = mxf2_t  - sigma2_hat*Sx;
mxxf2   = mxxf2_t - sigma2_hat*Sx2;
mf3     = mf3_t   - 3*sigma2_hat*mf;
mxf3    = mxf3_t  - 3*sigma2_hat*mxf;

M = [ mf,    mxf,   S0,   Sx  ;   % <r,1>=0
      mxf,   mxxf,  Sx,   Sx2 ;   % <r,x>=0
      mf2,   mxf2,  mf,   mxf ;   % <r,f>=0
      mxf2,  mxxf2, mxf,  mxxf];  % <r,xf>=0
mvec = [ mf2; mxf2; mf3; mxf3 ];

lambda = 1e-10 * (norm(M,'fro')/max(1,numel(M)))^2;% mild Tikhonov
theta_db = (M.'*M + lambda*eye(4)) \ (M.' * (-mvec));
%theta_db = pinv(M) *(-mvec);
b0_db = theta_db(1);  b1_db = theta_db(2);
c0_db = theta_db(3);  c1_db = theta_db(4);
b_x_db = b0_db + b1_db*x;
c_x_db = c0_db + c1_db*x;

fprintf('LS (deg-1):   b(x)=%.3f%+.3f x  ;  c(x)=%.3f%+.3f x\n', b0, b1, c0, c1);
fprintf('De-biased:    b^(x)=%.3f%+.3f x ;  c^(x)=%.3f%+.3f x\n\n', b0_db, b1_db, c0_db, c1_db);
% D) Reconstruct (nearest-root) for both fits
[f_best_ls_init,  f1_ls,  f2_ls,  choice_ls_init] = reconstruct_from_bc(I, b_x_ls, c_x_ls);
[f_best_db_init,  f1_db,  f2_db,  choice_db_init] = reconstruct_from_bc(I, b_x_db, c_x_db);
% E) Voting refinement (majority in a sliding window)
win  = 20;         % window size
ftol = 0.01;       % stop when <1% labels change between passes

[choice_ls, f_best_ls] = vote_labels(choice_ls_init, f1_ls, f2_ls, win, ftol);
[choice_db, f_best_db] = vote_labels(choice_db_init, f1_db, f2_db, win, ftol);

% F) TABLES (requested): initial (LS) and de-biased
T_initial = table( ...
    f1_ls, f2_ls, I, f_best_ls, choice_ls, ...
    'VariableNames', {'f1','f2','I_obs','f_best','label'} );

T_debiased = table( ...
    f1_db, f2_db, I, f_best_db, choice_db, ...
    'VariableNames', {'f1','f2','I_obs','f_best','label'} );

disp('--- Initial (LS + voting) table: first 40 rows ---');
disp(T_initial(1:min(400,height(T_initial)), :));

disp('--- De-biased (voted) table: first 40 rows ---');
disp(T_debiased(1:min(400,height(T_debiased)), :));

% (Optional) Save full tables
writetable(T_initial,'table_initial_ls.csv');
writetable(T_debiased,'table_debiased_db.csv');
fprintf('Saved CSV: table_initial_ls.csv, table_debiased_db.csv\n');

%
figure('Name','Reconstruction: LS (deg-1) vs de-biased (deg-1) with voting','Color','w');
subplot(3,1,1);
plot(xgrid, I, 'k-', 'LineWidth', 1.2); hold on;
plot(xgrid, f_best_ls, 'r--', 'LineWidth', 1.2);
plot(xgrid, f_best_db, 'b-.', 'LineWidth', 1.2);
legend('Observed I','Recon LS+vote','Recon de-biased+vote','Location','best'); grid on;
title('Degree-1 coefficients with voting');

subplot(3,1,2);
plot(xgrid, I - f_best_ls, 'r-', 'LineWidth', 1.0); hold on;
plot(xgrid, I - f_best_db, 'b-', 'LineWidth', 1.0);
yline(0,'k:'); grid on;
legend('Error (LS+vote)','Error (de-biased+vote)','Location','best');
xlabel('x'); ylabel('error');

subplot(3,1,3);
plot(xgrid, real(f1_db), 'g--', 'LineWidth',1); hold on;
plot(xgrid, real(f2_db), 'm--', 'LineWidth',1);
plot(xgrid, I, 'k-', 'LineWidth', 1);
legend('Re(root1) (de-biased)','Re(root2) (de-biased)','I(x)','Location','best'); grid on;
title('Roots of y^2 + b^(x) y + c^(x) = 0 (real parts)');

%% ---------- Local functions ----------
function [f_best, f1, f2, choice] = reconstruct_from_bc(I, b_x, c_x)
% Solve y^2 + b(x) y + c(x) = 0 pointwise; pick the root closer to I.
    b_x = b_x(:); c_x = c_x(:); I = I(:);
    D  = b_x.^2 - 4*c_x;
    sD = sqrt(complex(D,0));           % safe if tiny negative
    f1 = (-b_x + sD)/2;
    f2 = (-b_x - sD)/2;
    f1 = real(f1); f2 = real(f2);      % drop tiny imag parts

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
            else             choice(i) = prev(i);   % tie → keep
            end
        end
        f_best = f1; f_best(choice==2) = f2(choice==2);

        it = it + 1;
        num_changed = sum(prev ~= choice);
        fprintf('Voting pass %d: %d / %d labels changed\n', it, num_changed, N);
        changed = num_changed > frac_tol * N;
    end
end
%%
set(gcf, 'Color', 'w');
figure('Name','Function Noise: Original vs Reconstructed','Color','w');
subplot(2,1,1);
plot(xgrid, I, 'b-', 'LineWidth', 1.2); hold on;
plot(xgrid, f_best_ls, 'k-.', 'LineWidth', 1.2);
plot(xgrid, f_best_db, 'r-.', 'LineWidth', 1.2);
legend('Observed I','LS+vote','de-biased+vote','Location','best'); grid on;
title('Function Noise: Original $\tilde{f}$ vs Reconstructed $f$', ...
      'Interpreter', 'latex');


subplot(2,1,2);
plot(xgrid, I - f_best_db, 'k-', 'LineWidth', 1.0);
yline(0,'k:'); grid on;
legend('Error (de-biased+vote)','Location','best');
xlabel('x'); ylabel('error');