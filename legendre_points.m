function [x,w] = legendre_points(n, a, b)
    % Compute n Legendre nodes and weights on interval [a,b]
    % (Golub-Welsch algorithm)
    beta = 0.5 ./ sqrt(1 - (2*(1:n-1)).^(-2));  % recurrence coeffs
    T = diag(beta,1) + diag(beta,-1);           % Jacobi matrix
    [V,D] = eig(T);
    x = diag(D);                                % roots in [-1,1]
    w = 2 * V(1,:).^2;                          % weights on [-1,1]

    % Map to [a,b]
    x = (b-a)/2 * x + (a+b)/2;
    w = (b-a)/2 * w;
end
