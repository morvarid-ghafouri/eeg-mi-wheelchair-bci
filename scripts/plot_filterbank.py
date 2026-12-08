"""Plot the frequency response of the 9-band filter bank (4-40 Hz, 4-Hz bands).

    python scripts/plot_filterbank.py [out.png]

Needs no EEG data. The mu (8-12 Hz) and beta (13-30 Hz) ranges are shaded.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfreqz

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from eegmi.core import BANDS, FS  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else 'filterbank.png'
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.axvspan(8, 12, color='tab:red', alpha=0.10, label='mu (8-12 Hz)')
ax.axvspan(13, 30, color='tab:blue', alpha=0.08, label='beta (13-30 Hz)')
for i, (lo, hi) in enumerate(BANDS, start=1):
    sos = butter(3, [lo / (FS / 2), hi / (FS / 2)], 'bandpass', output='sos')
    w, h = sosfreqz(sos, worN=4096, fs=FS)
    ax.plot(w, np.abs(h) ** 2, lw=1.2)
    ax.text((lo + hi) / 2, 1.02, f'B{i}', ha='center', fontsize=8)
ax.set_xlim(0, 45)
ax.set_ylim(0, 1.15)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Power gain (one pass)')
ax.set_title('Filter bank: nine 4-Hz Butterworth sub-bands')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=200)
print('saved', out)
