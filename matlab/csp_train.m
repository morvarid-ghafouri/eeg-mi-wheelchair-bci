function W = csp_train(C1, C2, m)
%CSP_TRAIN  Two-class CSP from per-trial covariances.
%   W = CSP_TRAIN(C1, C2, m); C1, C2 : [c x c x n_k] trace-normalised covariances
%   W : [c x 2m] spatial filters (m most discriminative for each class)
%   Generalised eigenproblem Ra w = lambda (Ra + Rb) w; eigenvalues in [0, 1].
if nargin < 3, m = 2; end
Ra = mean(C1, 3); Rb = mean(C2, 3);
Ra = (Ra + Ra') / 2; Rb = (Rb + Rb') / 2;
[V, D] = eig(Ra, Ra + Rb);
[~, ord] = sort(diag(D), 'descend');
V = V(:, ord);
W = [V(:, 1:m), V(:, end - m + 1:end)];
end
