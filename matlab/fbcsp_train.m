function model = fbcsp_train(E, y, opts)
%FBCSP_TRAIN  Corrected filter-bank CSP pipeline (training data only).
%   E    : [c x t x n x n_bands] band-passed epochs of the TRAINING set (see MI_FILTER_BANK,
%          MI_EPOCHS)
%   opts : struct with fields (defaults)
%          m = 2 (CSP pairs), scheme = 'ovr', shrink = '' | 'diag' (shrinkage CSP),
%          select = 'mi' | 'fdr' | 'sffs', k = 16 (features kept by 'mi'/'fdr'),
%          classifier = 'lda' | 'vote' (LDA + kNN + nearest-mean vote)
if nargin < 3, opts = struct(); end
d = struct('m', 2, 'scheme', 'ovr', 'shrink', '', 'select', 'mi', 'k', 16, 'classifier', 'lda');
f = fieldnames(d);
for i = 1:numel(f), if ~isfield(opts, f{i}), opts.(f{i}) = d.(f{i}); end, end
y = y(:);
nb = size(E, 4);
F = []; model.csp = cell(1, nb);
for b = 1:nb
    C = trial_covs(E(:, :, :, b), opts.shrink);
    model.csp{b} = csp_multiclass(C, y, opts.m, opts.scheme);
    F = [F, csp_logvar(C, model.csp{b})]; %#ok<AGROW>
end
switch opts.select
    case 'mi',   [~, o] = sort(mi_feature_score(F, y), 'descend'); sel = o(1:min(opts.k, end));
    case 'fdr',  [~, o] = sort(fdr_feature_score(F, y), 'descend'); sel = o(1:min(opts.k, end));
    case 'sffs', sel = sffs_select(F, y);
    otherwise,   sel = 1:size(F, 2);
end
model.sel = sel; model.opts = opts;
model.lda = lda_train(F(:, sel), y);
model.Ftr = F(:, sel); model.ytr = y;
end
