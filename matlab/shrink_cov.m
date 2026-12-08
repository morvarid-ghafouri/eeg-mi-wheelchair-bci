function [S, lambda] = shrink_cov(X, target)
%SHRINK_COV  Analytic shrinkage covariance (Schafer & Strimmer 2005; Ledoit & Wolf 2004).
%   [S, lambda] = SHRINK_COV(X, target)
%   X      : [n_channels x n_times] (rows = variables)
%   target : 'diag' (default; unequal-variance diagonal target, "target D")
%            or 'identity' (scaled identity, Ledoit-Wolf)
%   Clean re-implementation of the diagonal-target shrinkage used by the thesis ("SVCSP"/
%   shrinkage-regularised CSP). The shrinkage intensity is estimated in closed form from the
%   trial itself; it never uses labels or test data.
if nargin < 2, target = 'diag'; end
X = X - mean(X, 2);
[p, n] = size(X);
S0 = (X * X') / n;
% variance of the sample covariance entries
W = zeros(p, p, n);
for t = 1:n, W(:, :, t) = X(:, t) * X(:, t)'; end
varS = n / (n - 1)^2 * sum((W - S0).^2, 3);
switch target
    case 'diag'
        off = ~eye(p);
        lambda = sum(varS(off)) / max(sum(S0(off).^2), eps);
        T = diag(diag(S0));
    case 'identity'
        mu = trace(S0) / p;
        T = mu * eye(p);
        lambda = sum(varS(:)) / max(sum(sum((S0 - T).^2)), eps);
    otherwise
        error('shrink_cov:target', 'unknown target');
end
lambda = min(max(lambda, 0), 1);
S = (1 - lambda) * S0 + lambda * T;
end
