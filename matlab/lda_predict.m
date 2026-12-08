function [yp, score] = lda_predict(mdl, F)
%LDA_PREDICT  Class and linear discriminant scores of an LDA_TRAIN model.
score = F * mdl.Si * mdl.mu' - 0.5 * sum((mdl.mu * mdl.Si) .* mdl.mu, 2)' + log(mdl.prior);
[~, i] = max(score, [], 2);
yp = mdl.cls(i)';
end
