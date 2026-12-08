function mdl = lda_train(F, y)
%LDA_TRAIN  Multi-class LDA with a shrinkage pooled covariance (no toolbox needed).
cls = unique(y(:))';
d = size(F, 2);
mu = zeros(numel(cls), d);
Z = [];
for k = 1:numel(cls)
    Fk = F(y == cls(k), :);
    mu(k, :) = mean(Fk, 1);
    Z = [Z; Fk - mu(k, :)]; %#ok<AGROW>
end
[S, ~] = shrink_cov(Z', 'identity');
mdl.cls = cls; mdl.mu = mu; mdl.Si = pinv(S);
mdl.prior = arrayfun(@(k) mean(y == k), cls);
end
