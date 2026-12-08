function [pos, typ, run] = mi_cue_positions(typ_seq, first_cue, period, run_lengths)
%MI_CUE_POSITIONS  Cue positions for a paced paradigm recorded as concatenated runs.
%   [pos, typ, run] = MI_CUE_POSITIONS(typ_seq, first_cue, period, run_lengths)
%   typ_seq     : class code of each cue within ONE run (same sequence in every run)
%   first_cue   : sample of the first cue inside a run (1-based)
%   period      : samples between consecutive cues
%   run_lengths : number of samples of each run, in the order they were concatenated
%   pos         : cue samples in the CONCATENATED signal, typ : labels, run : run index
%
%   FIX: the thesis script (typ_pos.m) repeated the positions of run 1 for all six runs
%   (no run offset). Every "trial" of runs 2..6 was therefore a copy of a run-1 trial,
%   train and test sets shared identical epochs, and within-session accuracy was inflated
%   (leakage). Here each run's cues are shifted by the cumulative length of the preceding runs.
typ_seq = typ_seq(:);
n = numel(typ_seq);
offsets = [0; cumsum(run_lengths(:))];
pos = []; typ = []; run = [];
for r = 1:numel(run_lengths)
    p = offsets(r) + first_cue + (0:n - 1)' * period;
    if p(end) > offsets(r + 1)
        error('mi_cue_positions:range', 'cue sequence does not fit in run %d', r);
    end
    pos = [pos; p]; typ = [typ; typ_seq]; run = [run; r * ones(n, 1)]; %#ok<AGROW>
end
end
