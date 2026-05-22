clear; clc;
load('case_2_data.mat');
X1 = real(squeeze(Xraw(1,:,1)));
width = size(X1, 2);
xgrid = 1:width;

% === Step 1: Fit and solve for roots ===
A = zeros(width, 4); b_vec = zeros(width, 1);
for x = 1:width
    I = X1(x);
    A(x, :) = [1, x, I, I * x];
    b_vec(x) = -I^2;
end
params = A \ b_vec;
b0 = params(3); b1 = params(4);
c0 = params(1); c1 = params(2);

b_x = b0 + b1 * xgrid;
c_x = c0 + c1 * xgrid;
fprintf('b(x) = %.6f + %.6f * x\n', b0, b1);
fprintf('c(x) = %.6f + %.6f * x \n', c0, c1);


% === Step 2: Compute roots and initial choice ===
f1 = zeros(1, width);
f2 = zeros(1, width);
f_choice = ones(1, width);
f_best = zeros(1, width);

for x = 1:width
    b = b_x(x);
    c = c_x(x);
    D = b^2 - 4 * c;
    I_obs = X1(x);
    if D < 0
        % Use real part only
        f1(x) = real((-b + sqrt(D)) / 2);
        f2(x) = real((-b - sqrt(D)) / 2);
    else
        f1(x) = (-b + sqrt(D)) / 2;
        f2(x) = (-b - sqrt(D)) / 2;
        if abs(f1(x) - I_obs) < abs(f2(x) - I_obs)
            f_best(x) = f1(x);
            f_choice(x) = 1;
        else
            f_best(x) = f2(x);
            f_choice(x) = 2;
        end
    end
end

% === Step 3: Voting refinement ===
%delta = 1e-6;
%w = choose_window_size_from_sigma(X1, f1, f2, delta, 'normal');
window_size = 10;   % plug back into your voting stage
pad = floor(window_size / 2);
changed = true;
iteration = 0;

while changed
    prev_choice = f_choice;
    for x = 1:width
        left = max(1, x - pad);
        right = min(width, x + pad);
        win = f_choice(left:right);

        n1 = sum(win == 1);
        n2 = sum(win == 2);
        if  n1 > n2
            f_best(x) = f1(x);
            f_choice(x) = 1;
        elseif  n2 > n1
            f_best(x) = f2(x);
            f_choice(x) = 2;
        end
        % 如果 n1 == n2，则不变
    end

    iteration = iteration + 1;
    num_changed = sum(prev_choice ~= f_choice);
    fprintf("Iteration %d: %d points changed\n", iteration, num_changed);
    changed = num_changed > 0.01 * width;
    %changed = false;
end

fprintf("Voting stopped after %d iterations.\n", iteration);

% === Step 4: Print table ===
fprintf('\n%-6s | %-10s | %-12s | %-10s | %-10s |  %-10s | %-8s | %-6s\n', ...
    'x', 'b(x)', 'c(x)', 'f1', 'f2', 'I_obs', 'Initial', 'Voted');
fprintf('%s\n', repmat('-', 1, 105));

for x = 1:width
    b_val = b_x(x);
    c_val = c_x(x);
    f1_val = f1(x);
    f2_val = f2(x);
    I_obs = X1(x);

    % Initial choice before voting
    if abs(f1_val - I_obs) < abs(f2_val - I_obs)
        initial_str = 'f1';
    else
        initial_str = 'f2';
    end

    % Voted result string
    if f_choice(x) == 1 
        voted_str = 'f1';
    elseif f_choice(x) == 2 
        voted_str = 'f2';
    end

    % Print line
    fprintf('%-6d | %10.4f | %12.4f | %10.3f | %10.3f | %10.3f | %-8s | %-6s\n', ...
        x, b_val, c_val, f1_val, f2_val, I_obs, initial_str, voted_str);
end
% === Step 5: Plot results ===

figure;
set(gcf, 'Color', 'w');
subplot(2,1,1);
plot(xgrid, X1, 'b-', 'LineWidth', 1.5); hold on;
plot(xgrid, f_best, 'r--', 'LineWidth', 1.5);
legend('Original', 'Reconstructed');
title('Original vs Reconstructed'); xlabel('x'); ylabel('Intensity'); grid on;

subplot(2,1,2);
plot(xgrid, X1 - f_best , 'k', 'LineWidth', 1.5);
title('Noise Estimate'); xlabel('x'); ylabel('$\tilde{f}-f$', 'Interpreter', 'latex');
 grid on;

figure;
plot(xgrid, f1, 'g--', xgrid, f2, 'm--');
legend('f1', 'f2'); title('Two Roots of Quadratic'); xlabel('x'); grid on;
