import subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
from cooldown import cool
cool()
with (p/'queue.log').open('a',encoding='utf8',buffering=1) as f:
 for name in ['run_points.py','compare_points.py','run_cleft.py']:
  f.write(f'\nSTART {name} {time.time()}\n')
  r=subprocess.run([sys.executable,'-u',str(p/name)],stdout=f,stderr=subprocess.STDOUT)
  f.write(f'END {name} status={r.returncode} {time.time()}\n')
  if r.returncode: sys.exit(r.returncode)

