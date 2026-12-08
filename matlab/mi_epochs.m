function E = mi_epochs(x, cue_pos, fs, win)
%MI_EPOCHS  Cut epochs relative to the cue.
%   E = MI_EPOCHS(x, cue_pos, fs, win)
%   x       : [n_samples x n_channels (x n_bands)] continuous (filtered) EEG
%   cue_pos : cue onset sample indices (1-based, in the SAME run/file as x)
%   win     : [t0 t1] seconds after the cue, default [0.5 2.5]
%   E       : [n_channels x n_times x n_trials (x n_bands)]
%
%   FIX: the thesis code used the whole event duration starting at the trial start (including
%   the fixation period and the cue-evoked potential). MI is analysed from 0.5 to 2.5 s after
%   the cue (Ang et al. 2012).
if nargin < 4 || isempty(win), win = [0.5 2.5]; end
n0 = round(win(1) * fs); n1 = round(win(2) * fs);
L = n1 - n0;
nb = size(x, 3);
E = zeros(size(x, 2), L, numel(cue_pos), nb);
for i = 1:numel(cue_pos)
    idx = cue_pos(i) + n0 : cue_pos(i) + n1 - 1;
    if idx(end) > size(x, 1), error('mi_epochs:range', 'epoch %d exceeds the signal', i); end
    for k = 1:nb
        E(:, :, i, k) = x(idx, :, k)';
    end
end
end
