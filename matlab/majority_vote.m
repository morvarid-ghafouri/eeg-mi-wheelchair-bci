function out = majority_vote(P, classes)
%MAJORITY_VOTE  Combine label predictions of several classifiers.
%   P : [n_classifiers x n_trials] predicted labels. Ties are broken by the first classifier
%   (the most reliable one should be listed first), not by the smallest label as in the
%   thesis version.
out = zeros(1, size(P, 2));
for i = 1:size(P, 2)
    votes = arrayfun(@(c) sum(P(:, i) == c), classes);
    best = classes(votes == max(votes));
    if numel(best) > 1 && any(best == P(1, i)), out(i) = P(1, i); else, out(i) = best(1); end
end
end
