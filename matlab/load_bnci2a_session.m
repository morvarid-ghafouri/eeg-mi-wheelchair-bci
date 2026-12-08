function [E, y] = load_bnci2a_session(file, bands, win, fs)
%LOAD_BNCI2A_SESSION  Band-passed MI epochs [22 x t x n x n_bands] and labels of one BNCI 2a file.
D = load(file); D = D.data;
E = []; y = [];
for r = 1:numel(D)
    R = D{r};
    if isempty(R.trial), continue, end              % EOG calibration runs
    x = R.X(:, 1:22);                               % 22 EEG channels
    Xb = mi_filter_bank(x, fs, bands, 4);           % filter the continuous run
    cue = R.trial(:) + 2 * fs;                      % cue 2 s after trial start
    E = cat(3, E, mi_epochs(Xb, cue, fs, win));
    y = [y; R.y(:)]; %#ok<AGROW>
end
end
