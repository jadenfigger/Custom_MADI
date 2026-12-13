import os
for env in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[env]='1'
import sys,platform,time,json,argparse
from pathlib import Path
from artifacts import write,read,sha,atomic,sources
import gate
from tests.bench import benchmark

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices='verify profile sign plan canary run freeze check analyze report'.split())
    parser.add_argument('folder',type=Path)
    parser.add_argument('value',nargs='?')
    a=parser.parse_args()
    stage,f,key=a.stage,a.folder,a.value
    if stage=='verify': return gate.verify(f)
    if stage=='profile': return write(f,benchmark())
    digest=gate.require(f,stage!='sign')
    if stage=='sign':
        if key!=digest: raise ValueError('inspect verification and supply receipt digest')
        return atomic(f/'GO',digest.encode())
    import production as p
    import numpy as np
    import scipy
    import outcomes
    if stage=='plan':
        records=dict(p.signal_jobs())|dict(p.fit_jobs())
        write(Path('sol/jobs.json'),records)
        for label,ids in [('signals',p.dict_signals),('calibration',[k for k in dict(p.fit_jobs()) if k.startswith('cal')]),
                          ('inference',[k for k in dict(p.fit_jobs()) if not k.startswith('cal')])]:
            atomic('sol/'+label+'.txt',('\n'.join(sorted(ids))+'\n').encode())
        return
    if stage=='canary':
        if platform.system()!='Linux' or not os.getenv('SLURM_JOB_ID'): raise RuntimeError('compute job required')
        from importlib.metadata import version
        for line in Path('environment/requirements.txt').read_text().splitlines():
            package,required=line.split('==')
            if version(package)!=required: raise RuntimeError('version mismatch '+package)
        expected=json.loads((f/'evidence.json').read_text())['profile']
        actual=benchmark()
        diff=max(abs(expected[k]['first']-actual[k]['first']) for k in ('train','reference'))
        passed=bool(diff<=1e-10 and actual['peak_bytes']<8*1024**3 and platform.system()=='Linux' and os.getenv('SLURM_JOB_ID'))
        write(p.root/'canary.json',dict(digest=digest,passed=passed,benchmark=actual,discrepancy=diff,
              job=os.getenv('SLURM_JOB_ID'),system=platform.uname(),cpu=platform.processor(),
              python=sys.version,numpy=np.__version__,scipy=scipy.__version__))
        if not passed: raise RuntimeError('site canary failed')
        return
    site=json.loads((p.root/'canary.json').read_text())
    if site['digest']!=digest or not site['passed']: raise RuntimeError('site blocked')
    if stage in ('run','freeze'):
        if not os.getenv('SLURM_JOB_ID') or platform.system()!='Linux': raise RuntimeError('compute jobs only')
        if stage=='freeze':
            p.audit()
            return write(p.root/'thresholds.json',p.thresholds())
        if (sys.version,np.__version__,scipy.__version__)!=(site['python'],site['numpy'],site['scipy']):
            raise RuntimeError('site version drift')
        return p.execute(key)
    p.integrity()
    if stage=='check': return print('Validated complete return')
    if stage=='analyze': return outcomes.analyze(Path('reports')/key)
    if stage=='report': return outcomes.report(Path('reports')/key,'../../'+f.as_posix()+'/verification.csv')

if __name__=='__main__': main()
