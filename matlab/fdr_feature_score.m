function score = fdr_feature_score(F, y)
%FDR_FEATURE_SCORE  Multi-class Fisher discriminant ratio of each feature (training data only).
%   score = sum_{a<b} (mu_a - mu_b)^2 / (var_a + var_b)
cls = unique(y(:));
score = zeros(1, size(F, 2));
for a = 1:numel(cls)
    for b = a + 1:numel(cls)
        Fa = F(y == cls(a), :); Fb = F(y == cls(b), :);
        score = score + (mean(Fa) - mean(Fb)).^2 ./ (var(Fa) + var(Fb) + eps);
    end
end
end
