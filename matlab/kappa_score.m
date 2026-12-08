function k = kappa_score(y_true, y_pred, n_classes)
%KAPPA_SCORE  Cohen's kappa with chance level 1/K (BCI Competition convention).
%   FIX: the thesis scripts used p_e = 0.2 for a four-class problem (correct: 0.25), which
%   inflates kappa.
if nargin < 3, n_classes = numel(unique(y_true)); end
acc = mean(y_true(:) == y_pred(:));
pe = 1 / n_classes;
k = (acc - pe) / (1 - pe);
end
