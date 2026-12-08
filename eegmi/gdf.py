"""Minimal reader for GDF 2.x files (BCI Competition IV dataset 2a).

Returns the signal in physical units (microvolts), the sampling rate and
the event table (positions are 0-based sample indices).
"""
import numpy as np

_DTYPES = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4',
           7: '<i8', 8: '<u8', 16: '<f4', 17: '<f8'}


def read_gdf(path):
    with open(path, 'rb') as f:
        raw = f.read()
    version = raw[0:8].decode('ascii', 'replace')
    # GDF 1.9x are drafts of GDF 2 and use the same header layout
    if not (version.startswith('GDF 2') or version.startswith('GDF 1.9')):
        raise ValueError(f'unsupported GDF version: {version}')
    head_len = int(np.frombuffer(raw, '<u2', 1, 184)[0]) * 256
    n_rec = int(np.frombuffer(raw, '<i8', 1, 236)[0])
    rec_num, rec_den = np.frombuffer(raw, '<u4', 2, 244)
    rec_dur = rec_num / rec_den
    ns = int(np.frombuffer(raw, '<u2', 1, 252)[0])

    o = 256
    labels = [raw[o + 16 * i:o + 16 * (i + 1)].decode('ascii', 'replace').strip('\x00 ')
              for i in range(ns)]
    o += 16 * ns + 80 * ns + 6 * ns + 2 * ns
    phys_min = np.frombuffer(raw, '<f8', ns, o); o += 8 * ns
    phys_max = np.frombuffer(raw, '<f8', ns, o); o += 8 * ns
    dig_min = np.frombuffer(raw, '<f8', ns, o); o += 8 * ns
    dig_max = np.frombuffer(raw, '<f8', ns, o); o += 8 * ns
    o += 68 * ns + 4 * ns * 3
    spr = np.frombuffer(raw, '<u4', ns, o).astype(int); o += 4 * ns
    gdftyp = np.frombuffer(raw, '<u4', ns, o).astype(int)

    if len(set(spr)) != 1 or len(set(gdftyp)) != 1:
        raise ValueError('mixed sampling rates or data types are not supported')
    dt = np.dtype(_DTYPES[gdftyp[0]])
    spr0 = spr[0]
    fs = spr0 / rec_dur
    rec_bytes = ns * spr0 * dt.itemsize
    data = np.frombuffer(raw, dt, n_rec * ns * spr0, head_len)
    # each record holds spr0 samples of channel 1, then channel 2, ...
    data = data.reshape(n_rec, ns, spr0).transpose(0, 2, 1).reshape(-1, ns).astype(float)

    # samples at the digital limits are overflow/missing (biosig marks them NaN)
    sat = (data <= dig_min) | (data >= dig_max)
    scale = (phys_max - phys_min) / (dig_max - dig_min)
    data = (data - dig_min) * scale + phys_min
    data[sat] = np.nan

    eo = head_len + n_rec * rec_bytes
    mode = raw[eo]
    if version >= 'GDF 1.94':
        n_ev = int.from_bytes(raw[eo + 1:eo + 4], 'little')   # uint24
    else:
        n_ev = int(np.frombuffer(raw, '<u4', 1, eo + 4)[0])
    p = eo + 8
    pos = np.frombuffer(raw, '<u4', n_ev, p).astype(int) - 1; p += 4 * n_ev
    typ = np.frombuffer(raw, '<u2', n_ev, p).astype(int); p += 2 * n_ev
    dur = np.zeros(n_ev, int)
    if mode == 3:
        p += 2 * n_ev  # channel
        dur = np.frombuffer(raw, '<u4', n_ev, p).astype(int)
    return {'data': data, 'fs': fs, 'labels': labels,
            'pos': pos, 'typ': typ, 'dur': dur}


if __name__ == '__main__':
    import sys
    g = read_gdf(sys.argv[1])
    print('fs', g['fs'], 'shape', g['data'].shape, 'NaN frac', np.isnan(g['data']).mean())
    print('labels', g['labels'])
    u, c = np.unique(g['typ'], return_counts=True)
    for t, n in zip(u, c):
        d = np.unique(g['dur'][g['typ'] == t])
        print(f'type {t}: {n} events, durations {d}')
