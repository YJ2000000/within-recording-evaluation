"""Run the evaluation audit on the UNIVERSE window table used in the paper and compare with the published values.

The window table is derived from the public UNIVERSE recordings by the pipeline in ../../xtask (it is not
redistributed). Usage: python universe_audit.py /path/to/windows
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
for xt in (os.path.join(HERE, '..', '..', 'xtask'), os.path.join(HERE, '..', '..', 'pipeline', 'xtask')):
    if os.path.isdir(xt):
        sys.path.insert(0, xt)   # project pipeline (block start times); set DATA_ROOT to the raw-data folder
import evalcontrols as ec
import mech as M

CARD = ['hr_mean', 'hr_std', 'rmssd', 'sdnn', 'pnn50']
FEATS = CARD + ['scl_mean', 'scl_slope', 'phasic_std', 'scr_rate', 'temp_mean', 'temp_slope', 'acc_std']


def load(windows_dir):
    df = pd.read_parquet(os.path.join(windows_dir, 'UNIVERSE_windows.parquet'))
    df.loc[df.ibi_valid < 0.8, CARD] = np.nan                       # cardiac features only from clean windows
    bt = M.block_times('UNIVERSE')                                   # task block start (min from the first task block)
    df = df.merge(bt, on=['pid', 'session', 'task'], how='left')
    out = pd.DataFrame(dict(person=df.pid.astype(str), session=df.session.astype(str),
                            block=df.pid.astype(str) + '|' + df.session.astype(str) + '|' + df.task.astype(str),
                            condition=np.where(df.level < 0, 'rest', df.family + ':' + df.level.astype(str)),
                            family=df.family, level=df.level,
                            t_start=df.start * 60 + df.t0, t_end=df.start * 60 + df.t1))
    out[FEATS] = df[FEATS].values
    out = ec.rest_normalise(out, FEATS, rest='rest')                 # rest preceded the tasks in every session
    return out[out.condition != 'rest'].dropna(subset=['t_start']).reset_index(drop=True)


def contrasts(d):
    lv = d[d['level'] >= 0].groupby('family')['level'].agg(['min', 'max', 'nunique'])
    return [(f'{f}:{r["min"]}', f'{f}:{r["max"]}') for f, r in lv.iterrows() if r['nunique'] >= 2]


def pooled(fn, d, pairs, **kw):
    s = pd.concat([fn(d, FEATS, a, b, **kw) for a, b in pairs])
    return ec.summarise(s.groupby(level=0).mean())


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('usage: DATA_ROOT=/path/to/raw python universe_audit.py /path/to/windows')
    d = load(sys.argv[1])
    pairs = contrasts(d)
    task_conds = sorted({c for p in pairs for c in p})
    res = {
        'random windows (paper 0.99)': pooled(ec.random_windows, d, pairs),
        'same session, 60 s gap (paper 0.88)': pooled(ec.same_session, d, pairs, gap=60),
        'another session (paper 0.45)': pooled(ec.cross_session, d, pairs),
        'leave one person out (paper 0.54)': pooled(ec.leave_one_person_out, d, pairs),
        'constant-block test, task blocks (paper 0.74)': ec.summarise(ec.constant_block_test(d, FEATS, task_conds)),
        'constant-block test, 60 s gap (paper 0.75)': ec.summarise(ec.constant_block_test(d, FEATS, task_conds, gap=60)),
    }
    for k, v in res.items():
        print(f'{k:48s} {v["auroc"]:.2f} ({v["lo"]:.2f}-{v["hi"]:.2f}), n = {v["n"]}')
