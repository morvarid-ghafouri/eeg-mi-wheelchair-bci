function smoke_test()
% SMOKE_TEST  Synthetic check of the corrected pipeline (runs in MATLAB or GNU Octave).
% Three classes differ in the band power of three different source channels.
if exist('OCTAVE_VERSION', 'builtin'), pkg load signal; end
rand('seed', 1); randn('seed', 1); %#ok<RAND>
fs = 100; c = 8; n_per = 30; L = 4 * fs;
bands = [8 12; 12 16; 16 24];
x = []; cue = []; y = [];
for i = 1:3 * n_per
    k = mod(i - 1, 3) + 1;
    seg = randn(L, c);
    t = (0:L - 1)' / fs;
    seg(:, k) = seg(:, k) + 0.8 * sin(2 * pi * 10 * t + rand * 2 * pi);   % class-specific 10 Hz source
    cue = [cue; size(x, 1) + 1]; y = [y; k]; x = [x; seg]; %#ok<AGROW>
end
Xb = mi_filter_bank(x, fs, bands, 4);
E = mi_epochs(Xb, cue, fs, [0.5 2.5]);
tr = mod(1:numel(y), 2) == 1; te = ~tr;                 % interleaved split, no overlap
for sel = {'mi', 'fdr', 'sffs'}
    opts = struct('select', sel{1}, 'k', 6, 'shrink', 'diag', 'classifier', 'vote');
    model = fbcsp_train(E(:, :, tr, :), y(tr), opts);
    yp = fbcsp_predict(model, E(:, :, te, :));
    fprintf('%-5s acc %.2f  kappa %.2f\n', sel{1}, mean(yp == y(te)), kappa_score(y(te), yp, 3));
    assert(mean(yp == y(te)) > 0.6, 'smoke test failed');
end
[pos, typ, run] = mi_cue_positions([1 2 3 4], 100, 50, [400 400 400]);
assert(isequal(pos', [100 150 200 250 500 550 600 650 900 950 1000 1050]));
mdl = fbcsp_train(E(:, :, tr, :), y(tr), struct('k', 6));
f = @(w) softmax_(lda_score_(mdl, w, fs, bands));
[cmd, t] = online_decision(f, x(cue(2):cue(2) + L - 1, :), fs, struct('classes', [1 2 3], 'thr', 0.5));
fprintf('online decision: class %d at %.1f s (true %d)\n', cmd, t, y(2));
disp('smoke test passed');
end

function p = softmax_(s)
p = exp(s - max(s)); p = p / sum(p);
end
function s = lda_score_(mdl, w, fs, bands)
Xb = mi_filter_bank(w', fs, bands, 4);
E = reshape(permute(Xb, [2 1 3]), size(Xb, 2), size(Xb, 1), 1, size(Xb, 3));
[~, s] = fbcsp_predict(mdl, E);
end
