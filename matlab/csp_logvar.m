function F = csp_logvar(C, model)
%CSP_LOGVAR  Normalised log-variance features of CSP-filtered epochs.
%   F = CSP_LOGVAR(C, model); C [c x c x n] covariances; F [n x n_features]
n = size(C, 3);
F = [];
for s = 1:numel(model.W)
    W = model.W{s};
    v = zeros(n, size(W, 2));
    for i = 1:n
        v(i, :) = diag(W' * C(:, :, i) * W)';
    end
    F = [F, log(v ./ sum(v, 2))]; %#ok<AGROW>
end
end
