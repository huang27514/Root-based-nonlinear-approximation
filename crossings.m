function xs = crossings(x, y)
    % Return x-locations where y(x) crosses zero (linear interpolation).
    s = sign(y);
    k = find(s(1:end-1).*s(2:end) < 0);
    xs = zeros(size(k));
    for i = 1:numel(k)
        t = -y(k(i)) / (y(k(i)+1) - y(k(i)) + eps);
        xs(i) = x(k(i)) + t*(x(k(i)+1) - x(k(i)));
    end
end
