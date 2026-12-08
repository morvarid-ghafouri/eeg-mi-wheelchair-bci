function Xb = mi_filter_bank(x, fs, bands, order)
%MI_FILTER_BANK  Parallel band-pass filter bank (zero-phase Butterworth).
%   Xb = MI_FILTER_BANK(x, fs, bands, order)
%   x     : continuous EEG, [n_samples x n_channels]
%   fs    : sampling rate (Hz)
%   bands : [n_bands x 2] pass bands in Hz, e.g. [4 8; 8 12; ...; 36 40]
%   order : Butterworth order (default 4)
%   Xb    : [n_samples x n_channels x n_bands]
%
%   FIX (vs. thesis code): every band is filtered from the ORIGINAL signal. The original
%   loop overwrote the signal with its own filtered version (s_t = filtfilt(b,a,s_t)), so
%   band k was the cascade of bands 1..k, which leaves almost no energy after band 2.
%   The continuous signal is filtered BEFORE epoching to avoid edge effects.
if nargin < 4, order = 4; end
x(isnan(x)) = 0;
Xb = zeros(size(x, 1), size(x, 2), size(bands, 1));
for k = 1:size(bands, 1)
    [b, a] = butter(order, bands(k, :) / (fs / 2), 'bandpass');
    Xb(:, :, k) = filtfilt(b, a, double(x));
end
end
