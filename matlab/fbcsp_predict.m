function [yp, score] = fbcsp_predict(model, E)
%FBCSP_PREDICT  Apply an FBCSP_TRAIN model to new epochs [c x t x n x n_bands].
F = [];
for b = 1:size(E, 4)
    C = trial_covs(E(:, :, :, b), model.opts.shrink);
    F = [F, csp_logvar(C, model.csp{b})]; %#ok<AGROW>
end
F = F(:, model.sel);
[yp, score] = lda_predict(model.lda, F);
if strcmp(model.opts.classifier, 'vote')
    p2 = knn_predict(model.Ftr, model.ytr, F, 5);
    mu = model.lda.mu;                                   % nearest class mean (Euclidean)
    [~, i3] = min(sum(F.^2, 2) - 2 * F * mu' + sum(mu.^2, 2)', [], 2);
    p3 = model.lda.cls(i3)';
    yp = majority_vote([yp'; p2'; p3'], model.lda.cls)';
end
end
