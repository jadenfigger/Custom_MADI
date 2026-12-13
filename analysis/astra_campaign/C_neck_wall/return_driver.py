"""Run in the study directory after retrieval. Writes only to a new report directory."""
import subprocess,sys
from pathlib import Path
if __name__=='__main__':
    gate,name=sys.argv[1:]
    if Path(name).name!=name or (Path('reports')/name).exists(): raise ValueError('use a new report ID')
    for stage in ['check','analyze','report']:
        subprocess.run([sys.executable,'study.py',stage,gate,name],check=True)
