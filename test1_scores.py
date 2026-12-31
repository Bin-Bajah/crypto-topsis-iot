"""Test 1: recompute weighted scores for 1,000 sampled profiles (seed 1).
Profile = one data size x priority order x hardware setup (373,248 in total).
Reads the authors' summary files only; formula follows Data_Analysis_Performance.py."""
import glob, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

base = os.path.expanduser(r'~\Desktop\crypto_project')
files = sorted(glob.glob(base + r'\authors_release\esm3_output\**\summary_best_config_*.csv', recursive=True))
assert len(files) == 24, f'expected 24 files, found {len(files)}'

HW = ['IoT CPU Frequency (MHz)', 'IoT CPU Core', 'IoT RAM (MB)',
      'IoT ROM (MB)', 'IoT Battery Capacity (mAh)', 'Active Current Draw (mA)']
COL = {'Duration': 'IoT Time (s)', 'RAM Usage': 'IoT RAM Usage (MB)',
       'ROM Usage': 'IoT ROM Usage (MB)', 'Battery Usage': 'IoT Battery Usage (mAh)'}
SCORES = ['Enc Weighted Score', 'Dec Weighted Score', 'Total Weighted Score']

picks = np.sort(np.random.default_rng(1).choice(24 * 15552, 1000, replace=False))
results = []

for i, path in enumerate(files):
    wanted = set((picks[picks // 15552 == i] % 15552).tolist())
    name = os.path.basename(path)[len('summary_best_config_'):-4]
    size, order = name.split('_', 1)
    order = order.split(' _ ')
    data = pd.read_csv(path, float_precision='round_trip')
    groups = data.groupby(HW)
    assert groups.ngroups == 15552
    for n, (key, g) in enumerate(groups):
        if n not in wanted:
            continue
        calc = {}
        for side in ('Enc', 'Dec'):
            cols = [f'{side} {COL[p]}' for p in order]
            inverted = 1 - MinMaxScaler().fit_transform(g[cols])
            score = inverted @ np.array([4, 3, 2, 1])
            ok = np.ones(len(g), bool)
            for kind in ('RAM', 'ROM', 'Battery'):
                ok &= g[f'{side} IoT {kind} Feasibility'].to_numpy() != 0
            calc[side] = np.where(ok, score, 0.0)
        total = calc['Enc'] + calc['Dec']
        feasible = (calc['Enc'] != 0) & (calc['Dec'] != 0)
        if feasible.any():
            best = int(np.where(feasible, total, -np.inf).argmax())
            label = g['Algorithm Used'].iloc[best]
        else:
            best, label = 0, 'Infeasible'
        stored_best = g['Best Performance Algorithm'].to_numpy()
        stored_label = g['Algorithm Used (Performance)'].to_numpy()[stored_best.argmax()]
        diff = max(np.abs(v - g[c].to_numpy()).max()
                   for v, c in zip((calc['Enc'], calc['Dec'], total), SCORES))
        results.append({'Data Size': size, 'Priority': ' > '.join(order),
                        **dict(zip(HW, key)), 'Max score difference': diff,
                        'Recomputed label': label, 'Stored label': stored_label,
                        'Scores match': diff <= 1e-9,
                        'Label match': label == stored_label and stored_best.sum() == 1
                                       and stored_best[best] == 1})
    print(f'{i + 1}/24 done', flush=True)

r = pd.DataFrame(results)
os.makedirs(base + r'\test1', exist_ok=True)
r.to_csv(base + r'\test1\test1_score_check.csv', index=False)
print('profiles checked:', len(r))
print('scores match:', int(r['Scores match'].sum()))
print('labels match:', int(r['Label match'].sum()))
print('largest difference:', r['Max score difference'].max())
