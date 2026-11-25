"""Controls for personalised evaluation of physiological state models.

In most laboratory workload and stress studies each condition is recorded as one contiguous block. A personal model
trained and tested on windows of the same recording can then separate the conditions by recognising the block or the
time of recording instead of the user's state. The functions below run the evaluation protocols and the five controls
described in the accompanying paper on any table of feature windows.

Input table (pandas DataFrame), one row per window:
    person      participant identifier
    session     recording session of that person (time stamps are relative to its start)
    block       identifier of one contiguous block of a single condition
    condition   condition of the block (e.g. 'easy', 'hard', 'rest')
    t_start     window start in seconds from the start of the session
    t_end       window end in seconds
    <features>  numeric feature columns

All AUROCs are within-person: computed per person (averaged over that person's sessions or blocks) and then summarised
across people with a person-level bootstrap interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

__all__ = ['REQUIRED', 'check_table', 'default_model', 'rest_normalise', 'without_slow_signals', 'gap_filter',
           'first_k_split', 'same_session', 'later_block', 'cross_session', 'random_windows', 'leave_one_person_out',
           'time_only', 'constant_block_test', 'shared_direction_test', 'repeated_condition_test', 'summarise',
           'audit_report']

REQUIRED = ['person', 'session', 'block', 'condition', 't_start', 't_end']
SLOW_PATTERNS = ('scl', 'eda', 'phasic', 'scr', 'temp')
TIME = '__time__'


# ------------------------------------------------------------------ helpers
def check_table(df: pd.DataFrame, features) -> None:
    missing = [c for c in REQUIRED + list(features) if c not in df.columns]
    if missing:
        raise ValueError(f'missing columns: {missing}')
    multi = df.groupby('block')['condition'].nunique()
    if (multi > 1).any():
        raise ValueError(f'blocks with more than one condition: {list(multi[multi > 1].index[:5])}')


def default_model(C: float = 1.0):
    """Logistic regression with median imputation and standardisation fitted on the training windows."""
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def rest_normalise(df: pd.DataFrame, features, rest: str = 'rest') -> pd.DataFrame:
    """z-score every feature within each person and session against that session's windows of the rest condition."""
    out = df.copy()
    for _, idx in out.groupby(['person', 'session']).groups.items():
        g = out.loc[idx]
        ref = g[g.condition == rest][features]
        if len(ref) < 2:
            out.loc[idx, features] = np.nan
            continue
        sd = ref.std().replace(0, np.nan)
        out.loc[idx, features] = (g[features] - ref.mean()) / sd
    return out


def without_slow_signals(features, patterns=SLOW_PATTERNS):
    """Drop slowly varying signals (electrodermal level and skin temperature by default)."""
    return [f for f in features if not any(p in f.lower() for p in patterns)]


def gap_filter(test: pd.DataFrame, train: pd.DataFrame, gap: float) -> np.ndarray:
    """Boolean mask of test windows that are at least `gap` seconds away from every training window of the same
    session (overlapping windows have negative distance)."""
    keep = np.ones(len(test), bool)
    if gap is None or len(train) == 0:
        return keep
    for s in test.session.unique():
        ti = (test.session == s).values
        tr = train[train.session == s]
        if len(tr) == 0:
            continue
        a0, a1 = tr.t_start.values[None, :], tr.t_end.values[None, :]
        w0, w1 = test.t_start.values[ti][:, None], test.t_end.values[ti][:, None]
        dist = np.maximum(a0 - w1, w0 - a1)
        keep[ti] = (dist >= gap).all(axis=1)
    return keep


def _auc(y, s) -> float:
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return np.nan


def _fit_score(train, test, features, model=None):
    X = train[features]
    if X.notna().any(axis=1).sum() < 4 or train.y.nunique() < 2:
        return None
    m = (model or default_model)()
    m.fit(X, train.y)
    return m.decision_function(test[features])


def first_k_split(g: pd.DataFrame, k: int = 6, gap: float = 0.0):
    """Within one person-session with a binary label `y`: training windows are the first k windows of the first block
    of each label; test windows are the later windows of the same blocks, starting after the last training window and
    at least `gap` seconds away from every training window."""
    train, test = [], []
    for _, h in g.groupby('y'):
        first_block = h.sort_values('t_start').block.iloc[0]
        b = h[h.block == first_block].sort_values('t_start')
        tr = b.head(k)
        te = b.iloc[k:]
        te = te[te.t_start >= tr.t_end.max()]
        train.append(tr); test.append(te)
    train, test = pd.concat(train), pd.concat(test)
    test = test[gap_filter(test, train, gap)]
    return train, test


def _label(df, a, b):
    d = df[df.condition.isin([a, b])].copy()
    d['y'] = (d.condition == b).astype(int)
    return d


def _per_person(rows) -> pd.Series:
    r = pd.DataFrame(rows, columns=['person', 'auc']).dropna()
    return r.groupby('person').auc.mean()


def _valid_test(test, min_per_class=3):
    return test.y.nunique() == 2 and test.y.value_counts().min() >= min_per_class


# ------------------------------------------------------------------ evaluation protocols (binary: a -> 0, b -> 1)
def same_session(df, features, a, b, k=6, gap=0.0, model=None) -> pd.Series:
    """Personal model trained on the first k windows of each condition block, tested on later windows of the same
    blocks. Per-person AUROC."""
    rows = []
    for (p, s), g in _label(df, a, b).groupby(['person', 'session']):
        if g.y.nunique() < 2:
            continue
        tr, te = first_k_split(g, k, gap)
        if not _valid_test(te):
            continue
        sc = _fit_score(tr, te, features, model)
        rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def later_block(df, features, a, b, k=6, model=None) -> pd.Series:
    """Same training windows as `same_session`; tested on later blocks of the same two conditions recorded in the same
    session (requires each condition to recur within a session)."""
    rows = []
    for (p, s), g in _label(df, a, b).groupby(['person', 'session']):
        if g.y.nunique() < 2:
            continue
        tr, _ = first_k_split(g, k)
        used = set(tr.block)
        te = g[~g.block.isin(used)]
        if not _valid_test(te):
            continue
        sc = _fit_score(tr, te, features, model)
        rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def cross_session(df, features, a, b, k=6, model=None) -> pd.Series:
    """Same training windows as `same_session`; tested on all windows of the same conditions in another session of the
    same person."""
    d = _label(df, a, b)
    rows = []
    for p, mine in d.groupby('person'):
        sessions = [s for s, g in mine.groupby('session') if g.y.nunique() == 2]
        for s in sessions:
            tr, _ = first_k_split(mine[mine.session == s], k)
            for s2 in sessions:
                if s2 == s:
                    continue
                te = mine[mine.session == s2]
                sc = _fit_score(tr, te, features, model)
                rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def random_windows(df, features, a, b, reps=5, seed=0, model=None) -> pd.Series:
    """Each person's windows of the two conditions split at random into halves (stratified by condition)."""
    rng = np.random.default_rng(seed)
    rows = []
    for (p, s), g in _label(df, a, b).groupby(['person', 'session']):
        if g.y.nunique() < 2:
            continue
        for _ in range(reps):
            tr = g.groupby('y', group_keys=False).sample(frac=0.5, random_state=int(rng.integers(1 << 31)))
            te = g.drop(tr.index)
            sc = _fit_score(tr, te, features, model)
            rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def leave_one_person_out(df, features, a, b, k=6, test='same_session', model=None) -> pd.Series:
    """Population model trained on all other people. test='same_session' scores it on the test windows of
    `same_session`; test='another_session' scores it on the windows used by `cross_session`, so that the two can be
    compared on identical windows."""
    d = _label(df, a, b)
    rows = []
    for p in d.person.unique():
        others = d[d.person != p]
        mine = d[d.person == p]
        sessions = [s for s, g in mine.groupby('session') if g.y.nunique() == 2]
        for s in sessions:
            if test == 'same_session':
                _, te = first_k_split(mine[mine.session == s], k)
                tests = [te] if _valid_test(te) else []
            else:
                tests = [mine[mine.session == s2] for s2 in sessions if s2 != s]
            for te in tests:
                sc = _fit_score(others, te, features, model)
                rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def time_only(protocol, df, a, b, **kw) -> pd.Series:
    """Run a protocol with time since session start as the only feature. Under protocols that test on the blocks
    used for training it scores 1.00 by construction; it shows how much a protocol can reward without any physiology."""
    d = df.copy()
    d[TIME] = d.t_start
    return protocol(d, [TIME], a, b, **kw)


# ------------------------------------------------------------------ controls without a load difference
def _halves(g):
    g = g.sort_values('t_start')
    mid = g.t_start.iloc[len(g) // 2]
    return g.assign(y=(g.t_start >= mid).astype(int))


def _half_split(g, k, gap):
    train = pd.concat([h.head(k) for _, h in g.groupby('y')])
    last = train.groupby('y').t_end.max()
    test = g[(g.t_start >= g.y.map(last)) & ~g.index.isin(train.index)]
    return train, test[gap_filter(test, train, gap)]


def constant_block_test(df, features, conditions=None, k=6, gap=0.0, model=None) -> pd.Series:
    """Label the first and second half of each constant block 0 and 1 and apply the same-session protocol within the
    block. There is no load difference, so a per-person AUROC above 0.5 measures how well the protocol rewards slow
    structure within a block (drift or autocorrelation)."""
    d = df if conditions is None else df[df.condition.isin(conditions)]
    rows = []
    for blk, g in d.groupby('block'):
        g = _halves(g)
        if g.y.nunique() < 2:
            continue
        tr, te = _half_split(g, k, gap)
        if not _valid_test(te):
            continue
        sc = _fit_score(tr, te, features, model)
        rows.append((g.person.iloc[0], _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


def _block_z(g, features):
    z = g[features].astype(float)
    sd = z.std().replace(0, np.nan)
    return ((z - z.mean()) / sd).fillna(0.0)


def _auc_cols(scores, y):
    r = stats.rankdata(scores, axis=0)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def shared_direction_test(df, features, conditions=None, k=6, n_perm=2000, seed=0) -> dict:
    """Score the test windows of the constant-block test along the direction of change learned from other people's
    blocks of the same condition (mean second-half minus first-half difference, features z-scored within each block).
    Its expected AUROC is 0.5 unless the within-block change has a direction shared across people. Inference uses a
    person-level sign-flip permutation (each person's two halves swapped as a whole).

    Returns dict(auroc, p, n_people, per_person)."""
    rng = np.random.default_rng(seed)
    d = df if conditions is None else df[df.condition.isin(conditions)]
    blocks = {}
    for blk, g in d.groupby('block'):
        g = _halves(g)
        if g.y.nunique() < 2:
            continue
        z = _block_z(g, features)
        diff = (z[g.y.values == 1].mean() - z[g.y.values == 0].mean()).fillna(0.0)
        _, te = _half_split(g, k, 0.0)
        if not _valid_test(te):
            continue
        blocks[blk] = dict(person=str(g.person.iloc[0]), cond=g.condition.iloc[0], z=z, diff=diff, test=te)
    people = sorted({v['person'] for v in blocks.values()})
    if len(people) < 4:
        return dict(auroc=np.nan, p=np.nan, n_people=len(people), per_person=pd.Series(dtype=float))
    pix = {p: i for i, p in enumerate(people)}
    S = rng.choice([-1.0, 1.0], size=(n_perm + 1, len(people))); S[0] = 1.0
    D = {}
    for v in blocks.values():
        D.setdefault((v['person'], v['cond']), []).append(v['diff'])
    D = {key: pd.concat(v, axis=1).mean(axis=1) for key, v in D.items()}
    per = {}
    for v in blocks.values():
        others = [key for key in D if key[1] == v['cond'] and key[0] != v['person']]
        if len(others) < 3:
            continue
        Dm = np.array([D[o][features].values for o in others])
        W = (S[:, [pix[o[0]] for o in others]] @ Dm) / len(others)
        W = W * S[:, [pix[v['person']]]]
        tz = v['z'].loc[v['test'].index, features].values
        per.setdefault(v['person'], []).append(_auc_cols(tz @ W.T, v['test'].y.values))
    pp = np.array([np.mean(a, axis=0) for a in per.values()])
    dist = pp.mean(axis=0)
    p = (1 + (dist[1:] >= dist[0]).sum()) / len(dist)
    return dict(auroc=float(dist[0]), p=float(p), n_people=len(per),
                per_person=pd.Series({k_: float(np.mean(a, axis=0)[0]) for k_, a in per.items()}))


def repeated_condition_test(df, features, condition, k=6, gap=0.0, pairs='adjacent', model=None) -> pd.Series:
    """Label two blocks of the same condition in one session 0 and 1 and apply the same-session protocol to them.
    pairs: 'adjacent' (consecutive repetitions) or 'all' (every pair of repetitions)."""
    d = df[df.condition == condition]
    rows = []
    for (p, s), g in d.groupby(['person', 'session']):
        order = g.groupby('block').t_start.min().sort_values().index.tolist()
        if len(order) < 2:
            continue
        if pairs == 'adjacent':
            combos = list(zip(order[:-1], order[1:]))
        else:
            combos = [(order[i], order[j]) for i in range(len(order)) for j in range(i + 1, len(order))]
        for b0, b1 in combos:
            h = g[g.block.isin([b0, b1])].assign(y=lambda x: (x.block == b1).astype(int))
            tr, te = first_k_split(h, k, gap)
            if not _valid_test(te):
                continue
            sc = _fit_score(tr, te, features, model)
            rows.append((p, _auc(te.y, sc) if sc is not None else np.nan))
    return _per_person(rows)


# ------------------------------------------------------------------ summary
def summarise(per_person: pd.Series, n_boot: int = 4000, seed: int = 0) -> dict:
    """Mean per-person AUROC with a percentile bootstrap interval over people."""
    x = pd.Series(per_person).dropna().values
    if len(x) == 0:
        return dict(auroc=np.nan, lo=np.nan, hi=np.nan, n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return dict(auroc=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(x))


def audit_report(df, features, a, b, k=6, gap=60.0, slow_patterns=SLOW_PATTERNS, rest=None, repeated=None,
                 n_perm=2000, n_boot=4000, seed=0) -> pd.DataFrame:
    """Run the evaluation protocols and the five controls for one binary contrast (a -> 0, b -> 1).

    rest: condition whose blocks are constant (used for the constant-block and shared-direction tests in addition to
          a and b); repeated: condition that recurs within a session (for the repeated-condition test).
    Returns one row per analysis with the mean per-person AUROC, a 95% bootstrap interval and the number of people."""
    check_table(df, features)
    slow_free = without_slow_signals(features, slow_patterns)
    const_conds = [c for c in (a, b, rest) if c is not None]
    specs = [
        ('protocol', 'random windows', lambda: random_windows(df, features, a, b, seed=seed)),
        ('protocol', 'same session', lambda: same_session(df, features, a, b, k)),
        ('protocol', f'same session, {gap:g} s gap', lambda: same_session(df, features, a, b, k, gap)),
        ('protocol', 'later block, same session', lambda: later_block(df, features, a, b, k)),
        ('protocol', 'another session', lambda: cross_session(df, features, a, b, k)),
        ('protocol', 'leave one person out', lambda: leave_one_person_out(df, features, a, b, k)),
        ('protocol', 'leave one person out, another-session windows',
         lambda: leave_one_person_out(df, features, a, b, k, test='another_session')),
        ('control', 'time-only baseline, same session', lambda: time_only(same_session, df, a, b, k=k)),
        ('control', 'time-only baseline, another session', lambda: time_only(cross_session, df, a, b, k=k)),
        ('control', f'same session without slow signals ({len(slow_free)} features)',
         lambda: same_session(df, slow_free, a, b, k, gap) if slow_free else pd.Series(dtype=float)),
        ('control', 'constant-block test', lambda: constant_block_test(df, features, const_conds, k)),
        ('control', f'constant-block test, {gap:g} s gap', lambda: constant_block_test(df, features, const_conds, k, gap)),
    ]
    if repeated is not None:
        specs.append(('control', f'repeated-condition test ({repeated})',
                      lambda: repeated_condition_test(df, features, repeated, k)))
    rows = []
    for kind, name, fn in specs:
        res = summarise(fn(), n_boot, seed)
        rows.append(dict(kind=kind, analysis=name, **res, p=np.nan))
    sd = shared_direction_test(df, features, const_conds, k, n_perm, seed)
    rows.append(dict(kind='control', analysis='shared-direction test (constant blocks)', auroc=sd['auroc'],
                     lo=np.nan, hi=np.nan, n=sd['n_people'], p=sd['p']))
    return pd.DataFrame(rows)
