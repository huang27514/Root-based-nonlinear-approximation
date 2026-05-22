clear;
clc;
width      = 400;      % spatial length
numFrames  = 1;        % only one frame
X          = zeros(1, width, numFrames);

% levels and noise
background_base = 25;
step_base       = 255;    % level after the jump
sigma_bg        = 150;
sigma_step      = 150;

% pick a single jump location (anywhere 2..width-1)
jumpIdx = round(width * 0.35);  % e.g., 35% across

% build the single-frame step signal
a = sigma_bg  * randn(1, jumpIdx);
b = sigma_step * randn(1, width - jumpIdx);
e = [a,b];
bg_part          = background_base + a;
step_part        = step_base       + b;
X(1, 1:jumpIdx, 1)       = bg_part;
X(1, jumpIdx+1:width, 1) = step_part;

% Save a one-frame video for visualization (optional)
v = VideoWriter('step_frame_horizontal.mp4', 'MPEG-4');
v.FrameRate = 1;  % single frame
open(v);
frame = repmat(uint8(squeeze(X(1,:,1))), 100, 1);  % make it taller to see better
writeVideo(v, frame);
close(v);

% Save the data
save('step_frame_horizontal.mat', 'X', 'jumpIdx');
%mean(e)
