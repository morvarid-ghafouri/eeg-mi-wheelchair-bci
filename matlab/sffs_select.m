function sel = sffs_select(F, y, max_feat, n_folds)
%SFFS_SELECT  Sequential floating forward selection scored by inner cross-validation.
%   sel = SFFS_SELECT(F, y, max_feat, n_folds) uses ONLY the training data F, y.
%   FIX: the thesis wrapper (mySFFS_C) scored every candidate subset on the TEST set and
%   kept the subset that maximised test accuracy, so the reported accuracy was optimistically
%   biased. It also had no backward (floating) step. Here every subset is scored by n-fold
%   cross-validated shrinkage-LDA accuracy inside the training data, and the best subset
%   found for any size is returned.
if nargin < 3, max_feat = min(12, size(F, 2)); end
if nargin < 4, n_folds = 5; end
fold = cv_folds(y, n_folds);
sel = [];
best_val = -inf(1, max_feat); best_set = cell(1, max_feat);
n_iter = 0;
while numel(sel) < max_feat && n_iter < 4 * max_feat
    n_iter = n_iter + 1;
    rest = setdiff(1:size(F, 2), sel);
    s = arrayfun(@(j) cv_acc(F(:, [sel j]), y, fold), rest);
    [v, i] = max(s);
    sel = [sel rest(i)]; %#ok<AGROW>
    if v > best_val(numel(sel)), best_val(numel(sel)) = v; best_set{numel(sel)} = sel; end
    % floating step: remove a feature while that beats the best subset of the smaller size
    while numel(sel) > 2
        s2 = arrayfun(@(j) cv_acc(F(:, setdiff(sel, j, 'stable')), y, fold), sel);
        [v2, i2] = max(s2);
        if v2 > best_val(numel(sel) - 1) + 1e-9
            sel(i2) = [];
            best_val(numel(sel)) = v2; best_set{numel(sel)} = sel;
        else
            break
        end
    end
end
[~, nbest] = max(best_val);
sel = best_set{nbest};
end

function a = cv_acc(F, y, fold)
c = 0;
for f = 1:max(fold)
    tr = fold ~= f; te = fold == f;
    c = c + sum(lda_predict(lda_train(F(tr, :), y(tr)), F(te, :)) == y(te));
end
a = c / numel(y);
end
