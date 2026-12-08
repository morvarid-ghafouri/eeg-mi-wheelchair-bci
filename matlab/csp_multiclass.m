function model = csp_multiclass(C, y, m, scheme)
%CSP_MULTICLASS  One-vs-rest ('ovr', default) or one-vs-one ('ovo') CSP.
%   model = CSP_MULTICLASS(C, y, m, scheme); C [c x c x n], y labels
%   model.W : cell array of [c x 2m] filter sets
%   FIX: the thesis functions hard-coded exactly four classes, called CSP with m = 1 in the
%   final scripts, and sorted the generalised eigenproblem of (Rh, Rf) rather than
%   (Rh, Rh + Rf). Any number of classes and m = 2 pairs (Ang et al. 2012) are used here.
if nargin < 3, m = 2; end
if nargin < 4, scheme = 'ovr'; end
cls = unique(y(:))';
model.W = {}; model.classes = cls; model.m = m; model.scheme = scheme;
switch scheme
    case 'ovr'
        for k = cls
            model.W{end + 1} = csp_train(C(:, :, y == k), C(:, :, y ~= k), m);
        end
    case 'ovo'
        for a = 1:numel(cls)
            for b = a + 1:numel(cls)
                model.W{end + 1} = csp_train(C(:, :, y == cls(a)), C(:, :, y == cls(b)), m);
            end
        end
end
end
