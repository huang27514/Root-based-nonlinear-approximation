function P = compute_legendre_all(x, N)
    % Compute Legendre polynomials P_0,...,P_N on points x using the
    % three-term recurrence:
    % (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x)
    x = x(:).';                      % ensure row vector for broadcasting
    P = zeros(N+1, numel(x));
    P(1,:) = 1;                      % P_0(x) = 1
    if N >= 1
        P(2,:) = x;                  % P_1(x) = x
    end
    for n = 1:N-1
        P(n+1+1,:) = ((2*n+1)*x.*P(n+1,:) - n*P(n,:)) / (n+1);
    end
end