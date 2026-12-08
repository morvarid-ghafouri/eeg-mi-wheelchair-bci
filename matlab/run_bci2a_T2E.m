% RUN_BCI2A_T2E  Corrected FBCSP evaluation on BCI Competition IV 2a: train on T, test once on E.
%
% Data: BNCI-Horizon release (A01T.mat ... A09E.mat, labels of E included),
%       https://bnci-horizon-2020.eu/database/data-sets/001-2014/ . Set DATA_DIR below.
% Everything that is chosen (CSP filters, selected features, classifier) is fitted on session T
% only; session E is used exactly once per subject. Kappa uses p_e = 1/4.
DATA_DIR = getenv('BNCI2014_001_DIR');
if isempty(DATA_DIR), DATA_DIR = fullfile('..', 'data', 'bnci2014_001'); end
if exist('OCTAVE_VERSION', 'builtin'), pkg load signal; end
bands = [4:4:36; 8:4:40]';          % nine parallel 4-Hz bands
win = [0.5 2.5];                     % s after the cue
opts = struct('m', 2, 'scheme', 'ovr', 'shrink', '', 'select', 'mi', 'k', 16, 'classifier', 'lda');
fs = 250;
res = zeros(9, 2);
for s = 1:9
    [ET, yT] = load_bnci2a_session(fullfile(DATA_DIR, sprintf('A%02dT.mat', s)), bands, win, fs);
    [EE, yE] = load_bnci2a_session(fullfile(DATA_DIR, sprintf('A%02dE.mat', s)), bands, win, fs);
    model = fbcsp_train(ET, yT, opts);
    yp = fbcsp_predict(model, EE);
    res(s, :) = [mean(yp == yE), kappa_score(yE, yp, 4)];
    fprintf('A%02d  acc %.3f  kappa %.3f\n', s, res(s, 1), res(s, 2));
end
fprintf('mean acc %.3f  mean kappa %.3f\n', mean(res(:, 1)), mean(res(:, 2)));

