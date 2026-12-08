"""Download external public MI datasets through MOABB into $MNE_DATA (default cache/mne_data).

    python scripts/fetch_external.py weibo        # Weibo2014, 10 subjects (Harvard Dataverse, doi:10.7910/DVN/27306)
    python scripts/fetch_external.py physionet    # PhysioNet EEGMMIDB imagery runs (ODC-By 1.0)
"""
import os
import sys

os.environ.setdefault('MNE_DATA', os.path.abspath('cache/mne_data'))
import mne  # noqa: E402

mne.set_config('MNE_DATA', os.environ['MNE_DATA'], set_env=True)
for k in ('MNE_DATASETS_WEIBO2014_PATH', 'MNE_DATASETS_EEGBCI_PATH'):
    mne.set_config(k, os.environ['MNE_DATA'], set_env=True)
from moabb.datasets import PhysionetMI, Weibo2014  # noqa: E402

which = sys.argv[1]
if which == 'weibo':
    ds = Weibo2014()
    for s in ds.subject_list:
        ds.data_path(s)
        print('weibo subject', s, 'ok', flush=True)
elif which == 'physionet':
    ds = PhysionetMI(imagined=True, executed=False)
    subs = [s for s in ds.subject_list if s not in (88, 92, 100, 104)]
    for s in subs[: int(sys.argv[2]) if len(sys.argv) > 2 else None]:
        ds.data_path(s)
        print('physionet subject', s, 'ok', flush=True)
