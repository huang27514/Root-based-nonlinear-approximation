%% Logistic sigmoid plot: f(x) = 1 / (1 + exp(-60x)) on [-1,1]

clear; clc; close all;

% Domain
x = linspace(-1, 1, 2000);
f = 1 ./ (1 + exp(-60 * x));

% Figure
figure('Color','w','Position',[200 200 800 500]);

plot(x, f, 'LineWidth', 2);
grid on; 
box on;

set(gca, 'FontSize', 16);
xlabel('x', 'FontSize', 18);
ylabel('f(x)', 'FontSize', 18);

ylim([0 1]);
xlim([-1 1]);

title(' sigmoid f(x)= 1/(1+e^{-60x}) ');
