function yp = knn_predict(Ftr, ytr, Fte, k)
%KNN_PREDICT  k-nearest-neighbour vote on z-scored features (scaling from TRAINING data only).
if nargin < 4, k = 5; end
mu = mean(Ftr, 1); sd = std(Ftr, 0, 1) + eps;
A = (Ftr - mu) ./ sd; B = (Fte - mu) ./ sd;
yp = zeros(size(B, 1), 1);
for i = 1:size(B, 1)
    [~, o] = sort(sum((A - B(i, :)).^2, 2));
    yp(i) = mode(ytr(o(1:k)));
end
end
