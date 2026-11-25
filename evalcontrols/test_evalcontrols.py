"""Checks of evalcontrols on simulated recordings with a known ground truth. Run: python -m pytest test_evalcontrols.py"""
import numpy as np
import pandas as pd
import pytest

import evalcontrols as ec


def simulate(n_people=16, sessions=('s1', 's2'), order=('rest', 'easy', 'hard'), block_min=6.0, load=0.0,
             drift=0.0, person_trend=0.0, seed=0, reverse_second=False):
    """10 s samples averaged into 30 s windows with a 10 s step. Features:
    hr    white noise plus `load` SD in the hard block
    temp  white noise plus a linear drift over the session of `drift` SD per minute (same sign for everyone) and a
          person- and block-specific trend of SD `person_trend` per minute (random sign)
    noise white noise"""
    rng = np.random.default_rng(seed)
    n = int(block_min * 6)
    rows = []
    for p in range(n_people):
        for si, s in enumerate(sessions):
            seq = list(order)
            if reverse_second and si == 1:
                seq = [seq[0]] + seq[1:][::-1]
            t_offset = 0.0
            for bi, cond in enumerate(seq):
                t = t_offset + 10.0 * np.arange(n)
                minutes = t / 60.0
                hr = rng.normal(size=n) + (load if cond == 'hard' else 0.0)
                temp = rng.normal(size=n) + drift * minutes + rng.normal(0, person_trend) * (minutes - minutes[0])
                noise = rng.normal(size=n)
                k = np.ones(3) / 3
                w = {name: np.convolve(x, k, mode='valid') for name, x in (('hr', hr), ('temp', temp), ('noise', noise))}
                for i in range(len(w['hr'])):
                    rows.append(dict(person=f'p{p:02d}', session=s, block=f'p{p:02d}|{s}|{bi}', condition=cond,
                                     t_start=t[i], t_end=t[i] + 30.0, hr=w['hr'][i], temp=w['temp'][i],
                                     noise=w['noise'][i]))
                t_offset = t[-1] + 10.0
    return pd.DataFrame(rows)


FEATS = ['hr', 'temp', 'noise']


def mean(s):
    return ec.summarise(s)['auroc']


def test_white_noise_is_at_chance():
    d = simulate(seed=1)
    assert 0.4 < mean(ec.same_session(d, FEATS, 'easy', 'hard')) < 0.6
    assert 0.4 < mean(ec.random_windows(d, FEATS, 'easy', 'hard')) < 0.6
    assert 0.4 < mean(ec.constant_block_test(d, FEATS)) < 0.6
    assert 0.4 < mean(ec.cross_session(d, FEATS, 'easy', 'hard')) < 0.6


def test_time_only_baseline_is_perfect_within_a_recording():
    d = simulate(seed=2)
    assert mean(ec.time_only(ec.same_session, d, 'easy', 'hard')) == pytest.approx(1.0)
    assert mean(ec.time_only(ec.cross_session, d, 'easy', 'hard')) == pytest.approx(1.0)


def test_time_only_baseline_fails_when_order_reverses():
    d = simulate(seed=3, reverse_second=True)
    assert mean(ec.time_only(ec.cross_session, d, 'easy', 'hard')) == pytest.approx(0.0)


def test_shared_drift_inflates_within_recording_but_not_another_session_with_reversed_order():
    d = simulate(seed=4, drift=0.3, reverse_second=True)
    assert mean(ec.constant_block_test(d, FEATS)) > 0.65
    assert mean(ec.same_session(d, FEATS, 'easy', 'hard')) > 0.75
    assert mean(ec.cross_session(d, FEATS, 'easy', 'hard')) < 0.6
    sd = ec.shared_direction_test(d, FEATS, n_perm=500)
    assert sd['auroc'] > 0.6 and sd['p'] < 0.05


def test_removing_slow_signals_removes_drift_inflation():
    d = simulate(seed=5, drift=0.15)
    slow_free = ec.without_slow_signals(FEATS)
    assert slow_free == ['hr', 'noise']
    assert 0.4 < mean(ec.same_session(d, slow_free, 'easy', 'hard')) < 0.6


def test_real_load_effect_survives_across_sessions():
    d = simulate(seed=6, load=1.0, reverse_second=True)
    assert mean(ec.cross_session(d, ['hr', 'noise'], 'easy', 'hard')) > 0.7


def test_person_specific_trends_have_no_shared_direction():
    d = simulate(seed=7, person_trend=0.3)
    assert mean(ec.constant_block_test(d, FEATS)) > 0.6
    assert ec.shared_direction_test(d, FEATS, n_perm=500)['p'] > 0.05


def test_repeated_condition_and_later_block():
    d = simulate(seed=8, order=('rest', 'easy', 'hard', 'easy', 'hard'), drift=0.15, block_min=4.0)
    assert mean(ec.repeated_condition_test(d, FEATS, 'easy')) > 0.65
    assert mean(ec.same_session(d, FEATS, 'easy', 'hard')) > mean(ec.later_block(d, FEATS, 'easy', 'hard'))


def test_gap_filter():
    train = pd.DataFrame(dict(session='s', t_start=[0.0, 10.0], t_end=[30.0, 40.0]))
    test = pd.DataFrame(dict(session='s', t_start=[30.0, 40.0, 70.0, 100.0], t_end=[60.0, 70.0, 100.0, 130.0]))
    assert ec.gap_filter(test, train, 0).tolist() == [False, True, True, True]
    assert ec.gap_filter(test, train, 60).tolist() == [False, False, False, True]


def test_rest_normalise_and_checks():
    d = simulate(n_people=4, seed=9)
    z = ec.rest_normalise(d, FEATS)
    rest = z[z.condition == 'rest'].groupby(['person', 'session'])['hr'].mean()
    assert np.allclose(rest.values, 0.0, atol=1e-9)
    bad = d.copy(); bad.loc[bad.index[0], 'condition'] = 'hard'
    with pytest.raises(ValueError):
        ec.check_table(bad, FEATS)


def test_audit_report_runs():
    d = simulate(n_people=8, seed=10, drift=0.1, order=('rest', 'easy', 'hard', 'easy', 'hard'), block_min=4.0)
    r = ec.audit_report(d, FEATS, 'easy', 'hard', rest='rest', repeated='easy', n_perm=200, n_boot=500)
    assert {'random windows', 'same session', 'another session', 'constant-block test'} <= set(r.analysis)
    assert r.loc[r.analysis == 'time-only baseline, same session', 'auroc'].item() == pytest.approx(1.0)


def test_population_on_another_session_windows():
    d = simulate(seed=11, load=1.0, reverse_second=True)
    pop = mean(ec.leave_one_person_out(d, ['hr', 'noise'], 'easy', 'hard', test='another_session'))
    assert pop > 0.7
