%% Manifold-noise step frame (white-noise eps) + uint8 outputs
clear; clc; close all;

% --- geometry & jump ---
width     = 400;
numFrames = 1;
jumpIdx   = round(0.35 * width);

% --- two levels ---
fL = 25; 
fR = 255;

% --- white noise epsilon everywhere (no mapping, no clipping before cast) ---
sigma_eps = 5000;                         % change noise strength here
eps_all   = sigma_eps * randn(1, width);

% --- solve (f - fL)(f - fR) + eps = 0  →  f = (A ± sqrt(Δ0 - 4ε))/2 ---
A      = fL + fR;                       % 280
B      = fL * fR;                       % 6375
Delta0 = A^2 - 4*B;                     % 52900

sqrtD   = sqrt(Delta0 - 4*eps_all);     % may be complex
f_small = (A - sqrtD)/2;                % smaller root (left side)
f_large = (A + sqrtD)/2;                % larger  root (right side)

% --- assemble RAW (double) and then uint8 (display/export) ---
Xraw = zeros(1, width, numFrames);      % raw double (no clamp)
Xraw(1, 1:jumpIdx, 1)        = real(f_small(1:jumpIdx));
Xraw(1, jumpIdx+1:width, 1)  = real(f_large(jumpIdx+1:width));

X8 = uint8(Xraw);                        % uint8 view (MATLAB clamps to [0,255])

% -------- quick plots --------
figure('Name','Raw double (no clamp before cast)'); 
plot(squeeze(Xraw)); grid on; title('Raw (real part)');
xlabel('pixel'); ylabel('intensity (double)');

figure('Name','uint8 view');
image(X8); axis image; colormap(gray); colorbar; title('uint8 (auto-clamped by cast)');

% -------- optional: tall-strip video from uint8 --------
v = VideoWriter('step_frame_horizontal_manifold_uint8.mp4','MPEG-4');
v.FrameRate = 1; open(v);
frame = repmat(X8(1,:,1), 100, 1);      % make taller for visibility
writeVideo(v, frame); close(v);

% -------- save both raw and uint8 --------
save('step_manifold.mat', ...
     'Xraw','X8','jumpIdx','sigma_eps','eps_all','fL','fR');
