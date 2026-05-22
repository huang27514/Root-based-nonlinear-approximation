% Degree-0 / Degree-1(best-of-3) / Degree-2 (constant-coefficient, 2 params each)
% Target: f(x) = sin(10*pi*x)

clear; clc; close all;

% ---------- Gauss–Legendre nodes & weights on [-1,1] ----------
Nquad = 1000;
[x_leg, w_leg] = legendre_points(Nquad, -1, 1);
[x, idx] = sort(x_leg);                 % sort nodes for nice plots
w = w_leg(idx).';
x = x(:);  w = w(:);

Ws    = sqrt(w);
wMult = @(A) bsxfun(@times, A, Ws);
L2err = @(r) sqrt(sum(w .* (r.^2)) / sum(w));    % weighted RMS on [-1,1]

% ---------- Target ----------
f = sin(10*pi*x);

% ===== Degree-0 (2 params): linear polynomial fit f ~ c0 + c1 x =====
A0  = [ones(size(x)), x];
Aw0 = wMult(A0);   yw0 = Ws .* f;
[Q0,R0] = qr(Aw0, 0);
theta0  = R0 \ (Q0' * yw0);              % [c0; c1]
c0 = theta0(1); c1 = theta0(2);
f_deg0 = A0 * theta0;
err0   = L2err(f - f_deg0);

% ===== Degree-1 (2 params): choose BEST of three 2-parameter variants =====
deg1_models = {};  % to record names and params
deg1_errs   = [];
deg1_fhats  = [];

% --- Variant A: f ~ c + b x  (recovers degree-0; 2 params) ---
A1A  = [ones(size(x)), x];
Aw1A = wMult(A1A);   yw1A = Ws .* f;
[Q1A,R1A] = qr(Aw1A, 0);
theta1A   = R1A \ (Q1A' * yw1A);         % [c; b]
cA = theta1A(1);  bA = theta1A(2);
f1A = cA + bA*x;
e1A = L2err(f - f1A);
deg1_models{end+1} = sprintf('A: f = c + b x  (c=%.3g, b=%.3g)', cA, bA);
deg1_errs(end+1)   = e1A;
deg1_fhats(:,end+1)= f1A;

% --- Variant B: f ~ c + b (x f)  => (1 - b x) f = c  => fhat = c./(1 - b x) ---
A1B  = [ones(size(x)), x.*f];
Aw1B = wMult(A1B);   yw1B = Ws .* f;
[Q1B,R1B] = qr(Aw1B, 0);
theta1B   = R1B \ (Q1B' * yw1B);         % [c; b]
cB = theta1B(1);  bB = theta1B(2);
denB = (1 - bB*x);
% numerical safety
maskB = (abs(denB) < 1e-12);  denB(maskB) = 1e-12.*sign(denB(maskB));
f1B  = cB ./ denB;
e1B  = L2err(f - f1B);
deg1_models{end+1} = sprintf('B: (1 - b x) f = c  (c=%.3g, b=%.3g)', cB, bB);
deg1_errs(end+1)   = e1B;
deg1_fhats(:,end+1)= f1B;

% --- Variant C: f ~ c + a (x^2 f)  => (1 - a x^2) f = c  => fhat = c./(1 - a x^2) ---
A1C  = [ones(size(x)), (x.^2).*f];
Aw1C = wMult(A1C);   yw1C = Ws .* f;
[Q1C,R1C] = qr(Aw1C, 0);
theta1C   = R1C \ (Q1C' * yw1C);         % [c; a]
cC = theta1C(1);  aC = theta1C(2);
denC = (1 - aC*(x.^2));
maskC = (abs(denC) < 1e-12);  denC(maskC) = 1e-12.*sign(denC(maskC));
f1C  = cC ./ denC;
e1C  = L2err(f - f1C);
deg1_models{end+1} = sprintf('C: (1 - a x^2) f = c  (c=%.3g, a=%.3g)', cC, aC);
deg1_errs(end+1)   = e1C;
deg1_fhats(:,end+1)= f1C;

% --- Pick best Degree-1 variant ---
[err1, bestIdx] = min(deg1_errs);
f_deg1 = deg1_fhats(:,bestIdx);
best_deg1_desc = deg1_models{bestIdx};

% ===== Degree-2 (2 params): quadratic-manifold fit y^2 + a y + b ≈ 0 =====
A2  = [f, ones(size(f))];
Aw2 = wMult(A2);   yw2 = Ws .* (-f.^2);
[Q2,R2] = qr(Aw2, 0);
theta2  = R2 \ (Q2' * yw2);              % [a; b]
a2 = theta2(1);  b2 = theta2(2);

disc = a2^2 - 4*b2;                         % discriminant (constant)
if isreal(disc) && disc >= 0
    r1 = (-a2 - sqrt(disc))/2;
    r2 = (-a2 + sqrt(disc))/2;
else
    sD = sqrt(complex(disc));
    r1 = real((-a2 - sD)/2);
    r2 = real((-a2 + sD)/2);
end
% Piecewise-constant branch: choose root closer to f(x) at each x
use_r1  = abs(f - r1) <= abs(f - r2);
f_deg2  = r1*ones(size(x));  f_deg2(~use_r1) = r2;
err2    = L2err(f - f_deg2);

% ----- Report -----
fprintf('Nquad = %d (Gauss–Legendre)\n', Nquad);
fprintf('Degree-0  (poly, 2p):      f ~ c + b x                 => c=%.6g, b=%.6g,  L2err=%.3e\n', c0, c1, err0);
fprintf('Degree-1  (best-of-3, 2p): %s,  L2err=%.3e\n', best_deg1_desc, err1);
fprintf('Degree-2  (manifold, 2p):  y^2 + a y + b ≈ 0           => a=%.6g, b=%.6g,  L2err=%.3e\n', a2, b2, err2);

% ----- Plots -----
figure('Name','Approximations vs truth','Color','w');
plot(x, f,      'k-', 'LineWidth', 2); hold on; grid on;
plot(x, f_deg0, 'g--', 'LineWidth', 1.8);
plot(x, f_deg1, 'r-.', 'LineWidth', 1.8);
plot(x, f_deg2, 'b:',  'LineWidth', 2.2);
xlabel('x'); ylabel('value');
title('$f(x)=\sin(10\pi x)$','Interpreter','latex');
legend('truth', ...
       sprintf('deg-0 (L2=%.2e)', err0), ...
       sprintf('deg-1 best (L2=%.2e)', err1), ...
       sprintf('deg-2 (L2=%.2e)', err2), ...
       'Location','best');