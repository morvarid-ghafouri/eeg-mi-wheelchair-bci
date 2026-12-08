function [cmd, t_dec] = online_decision(score_fun, x, fs, opts)
%ONLINE_DECISION  Sliding-window decision layer (100 ms step) with evidence accumulation.
%   [cmd, t_dec] = ONLINE_DECISION(score_fun, x, fs, opts)
%   score_fun : handle, p = score_fun(window) -> class posterior row vector for one window
%               [c x win_samples]; it must come from a model trained on calibration data only
%   x         : [n_samples x c] signal from the cue (or from the start of a free period)
%   opts      : win = 2.0 s, step = 0.1 s, n_acc = 5 windows, thr = 0.6, classes
%   cmd       : issued class (0 = no command / rest), t_dec : decision time in s (NaN if none)
%   The thesis online scripts updated every 100 ms but issued the arg-max of each window; this
%   version averages the posteriors of the last n_acc windows and abstains below a threshold,
%   which reduces false activations during idle periods.
d = struct('win', 2.0, 'step', 0.1, 'n_acc', 5, 'thr', 0.6, 'classes', []);
f = fieldnames(d);
for i = 1:numel(f), if ~isfield(opts, f{i}), opts.(f{i}) = d.(f{i}); end, end
L = round(opts.win * fs); S = round(opts.step * fs);
buf = [];
cmd = 0; t_dec = NaN;
for s0 = 1:S:size(x, 1) - L + 1
    p = score_fun(x(s0:s0 + L - 1, :)');
    buf = [buf; p(:)']; %#ok<AGROW>
    if size(buf, 1) > opts.n_acc, buf(1, :) = []; end
    if size(buf, 1) == opts.n_acc
        pm = mean(buf, 1);
        [v, k] = max(pm);
        if v >= opts.thr
            cmd = opts.classes(k); t_dec = (s0 + L - 1) / fs;
            return
        end
    end
end
end
