"""Cohort driver for dwi.py: 3 verified downloads ahead, one person computed at a time, resumable. Failures are logged, never hidden."""
import json, shutil, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import retrieve, dwi, qcfig, anat
from account import PRIVATE
def main():
    tab = retrieve.table(); subs = sorted(tab.index[tab.index.str.contains('eddy_corrected_data.nii')].str.extract(r'(sub-\d+)')[0].unique()); todo = [s for s in subs if not (PRIVATE / 'dwi_qc' / f'{s}.json').exists()]; log = open(PRIVATE / 'run_dwi.log', 'a')
    def say(*a): print(time.strftime('%H:%M:%S'), *a, file=log, flush=True)
    say('start', len(todo), 'of', len(subs)); fails = 0
    def get(s):
        while shutil.disk_usage(PRIVATE).free < 40e9: time.sleep(60)
        return [retrieve.fetch(p, tab) for p in (f'derivatives/eddy_qc/preprocessed/{s}/{s}_eddy_corrected_data.nii.gz', f'{s}/ses-02/dwi/{s}_ses-02_acq-CHARMED_dir-AP_part-mag_dwi.nii.gz')]
    with ThreadPoolExecutor(3) as ex:
        q = {}
        for i, s in enumerate(todo):
            for z in todo[i:i+4]: q.setdefault(z, ex.submit(get, z))
            try:
                q.pop(s).result(); f = anat.FS / s / 'mri/mask.mgz'; t = time.time()
                while not (f.exists() and time.time() - f.stat().st_mtime > 20):
                    if time.time() - t > 6*3600: raise TimeoutError('no segmentation')
                    time.sleep(10)
                r = dwi.main(s); qcfig.main(s); say('ok', s, r['seconds'], 'sigma', round(r['sigma_abs_cortex'], 1), 'S6000', round(r['cortex_S6000'], 3))
            except Exception as e: fails += 1; say('FAIL', s, repr(e)); traceback.print_exc(file=log)
    say('finished, failures', fails); return fails
if __name__ == '__main__': sys.exit(bool(main()))
