function fold = cv_folds(y, k, seed)
%CV_FOLDS  Stratified fold index 1..k for each trial (deterministic).
if nargin < 3, seed = 0; end
rand('seed', seed); %#ok<RAND>  (works in MATLAB and Octave)
y = y(:); fold = zeros(size(y));
for c = unique(y)'
    idx = find(y == c);
    idx = idx(randperm(numel(idx)));
    fold(idx) = mod(0:numel(idx) - 1, k) + 1;
end
end
