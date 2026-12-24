"""The gate must refuse every incomplete state. Works on a temporary copy of the lock; calls gate() only, so no data can be read."""
import json, sys, tempfile; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import closing_test as c
lock = (c.HERE/'PLAN_LOCK.json').read_text(); T = Path(tempfile.mkdtemp()); c.HERE = T; c.PRIV = T
def t(name, want):
    try: c.gate(); got = 'allowed'
    except AssertionError as e: got = str(e)[:75]
    print('ok ' if (got == 'allowed') == want else 'BAD', f'{name:36s}', got)
t('no lock', False); (T/'PLAN_LOCK.json').write_text(lock); t('no approval', False)
(T/'APPROVAL.txt').write_text('approved, run'); t('approval not tied to this lock', False); (T/'APPROVAL.txt').write_text('yes '+c.sha(T/'PLAN_LOCK.json')); t('wrong words', False)
(T/'APPROVAL.txt').write_text('approved, run '+c.sha(T/'PLAN_LOCK.json')); t('lock and approval complete', True); (T/'results_real.json').write_text('{}'); t('second run', False); (T/'results_real.json').unlink()
j = json.loads(lock); f = [k for k in j['sha256'] if k.endswith('parcels_DKT.csv')][0]; j['sha256'][f] = '0'*64; (T/'PLAN_LOCK.json').write_text(json.dumps(j)); (T/'APPROVAL.txt').write_text('approved, run '+c.sha(T/'PLAN_LOCK.json')); t('input table changed', False)
