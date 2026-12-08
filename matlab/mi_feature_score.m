function score = mi_feature_score(F, y, nbins)
%MI_FEATURE_SCORE  Mutual information I(feature; class) with histogram estimates.
%   score = MI_FEATURE_SCORE(F, y, nbins); F [n x d] TRAINING features only, y labels
%   FIX: the thesis version also histogrammed the class label into 15 bins and was applied to
%   train + test features in some scripts. Labels are treated as discrete here, bin edges
%   come from the training data only, and the function must be called inside the training
%   fold (see FBCSP_TRAIN / SFFS_SELECT).
if nargin < 3, nbins = 10; end
cls = unique(y(:));
n = size(F, 1);
score = zeros(1, size(F, 2));
for j = 1:size(F, 2)
    edges = linspace(min(F(:, j)), max(F(:, j)) + eps, nbins + 1);
    bx = discretize_(F(:, j), edges);
    px = accumarray(bx, 1, [nbins 1]) / n;
    I = 0;
    for k = 1:numel(cls)
        sel = y(:) == cls(k);
        pk = mean(sel);
        pxk = accumarray(bx(sel), 1, [nbins 1]) / n;
        nz = pxk > 0;
        I = I + sum(pxk(nz) .* log2(pxk(nz) ./ (px(nz) * pk)));
    end
    score(j) = I;
end
end

function b = discretize_(x, edges)
b = zeros(size(x));
for i = 1:numel(x)
    b(i) = find(x(i) >= edges(1:end - 1), 1, 'last');
end
b = max(b, 1);
end
