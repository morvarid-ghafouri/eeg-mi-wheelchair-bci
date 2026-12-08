function C = trial_covs(E, shrink)
%TRIAL_COVS  Trace-normalised covariance of every epoch.
%   C = TRIAL_COVS(E, shrink) ; E [n_channels x n_times x n_trials], C [c x c x n]
%   shrink: '' (sample covariance, default), 'diag' or 'identity' (see SHRINK_COV)
if nargin < 2, shrink = ''; end
[c, ~, n] = size(E);
C = zeros(c, c, n);
for i = 1:n
    x = E(:, :, i);
    if isempty(shrink)
        x = x - mean(x, 2);
        S = x * x' / size(x, 2);
    else
        S = shrink_cov(x, shrink);
    end
    C(:, :, i) = S / trace(S);
end
end
