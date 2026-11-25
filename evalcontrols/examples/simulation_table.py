"""What each protocol and control returns on simulated recordings with a known ground truth (Supplementary Table S16).
16 people, two sessions; each session is rest, easy and hard blocks of 6 min; in the second session the order of easy
and hard is reversed. Features: heart rate (hr), skin temperature (temp) and a noise feature."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import evalcontrols as ec
from test_evalcontrols import simulate

SCEN = [('no signal (white noise)', dict()),
        ('drift shared across people (temp, 0.3 SD/min)', dict(drift=0.3)),
        ('person-specific trends (temp, random sign)', dict(person_trend=0.3)),
        ('real load effect (hr +1 SD in hard)', dict(load=1.0)),
        ('real load effect + shared drift', dict(load=1.0, drift=0.3))]
F = ['hr', 'temp', 'noise']
rows = []
for i, (name, kw) in enumerate(SCEN):
    d = ec.rest_normalise(simulate(seed=100 + i, reverse_second=True, **kw), F)
    m = lambda s: ec.summarise(s, n_boot=2000)['auroc']
    sd = ec.shared_direction_test(d, F, n_perm=1000)
    rows.append({'Scenario': name,
                 'Random windows': m(ec.random_windows(d, F, 'easy', 'hard')),
                 'Same session': m(ec.same_session(d, F, 'easy', 'hard')),
                 'Another session': m(ec.cross_session(d, F, 'easy', 'hard')),
                 'Population, another session': m(ec.leave_one_person_out(d, F, 'easy', 'hard', test='another_session')),
                 'Time-only, same session': m(ec.time_only(ec.same_session, d, 'easy', 'hard')),
                 'Time-only, another session': m(ec.time_only(ec.cross_session, d, 'easy', 'hard')),
                 'Same session without slow signals': m(ec.same_session(d, ec.without_slow_signals(F), 'easy', 'hard')),
                 'Constant-block test': m(ec.constant_block_test(d, F)),
                 'Shared-direction test': sd['auroc'], 'Shared-direction p': sd['p']})
    print(name, 'done', flush=True)
out = pd.DataFrame(rows)
dest = sys.argv[1] if len(sys.argv) > 1 else 'evalcontrols_simulation.csv'
out.to_csv(dest, index=False)
print(out.round(2).to_string(index=False))
