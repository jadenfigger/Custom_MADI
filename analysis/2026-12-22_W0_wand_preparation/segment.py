"""N4 bias correction (SimpleITK; same settings as C2) for every ses-02 T1w, then writes the FastSurfer subject list.
usage: segment.py n4 <k> <n>   |   segment.py list"""
import sys, SimpleITK as sitk
from pathlib import Path
W = Path(__file__).resolve().parents[2] / 'data/external/wand_w0_private'; T1 = sorted((W / 'downloads').glob('sub-*/ses-02/anat/*ses-02_T1w.nii.gz'))
(W / 'n4').mkdir(exist_ok=True); (W / 'fastsurfer').mkdir(exist_ok=True)
if sys.argv[1] == 'n4':
    for p in T1[int(sys.argv[2])::int(sys.argv[3])]:
        o = W / 'n4' / p.name[:9] / 'T1.nii.gz'; o.parent.mkdir(exist_ok=True)
        if o.exists(): continue
        i = sitk.ReadImage(str(p), sitk.sitkFloat32); m = sitk.OtsuThreshold(i, 0, 1, 200); f = sitk.N4BiasFieldCorrectionImageFilter(); f.SetNumberOfThreads(2)
        f.Execute(sitk.Shrink(i, [4]*3), sitk.Shrink(m, [4]*3)); t = o.with_name(o.name.replace('.nii.gz', '_tmp.nii.gz')); sitk.WriteImage(i / sitk.Exp(f.GetLogBiasFieldAsImage(i)), str(t)); t.replace(o)
else:
    d = [o for o in sorted((W / 'n4').glob('sub-*/T1.nii.gz')) if not (W / 'fastsurfer' / o.parent.name / 'mri/mask.mgz').exists()]
    (W / 'fastsurfer_list.txt').write_text('\n'.join(o.as_posix() for o in d) + '\n'); print(len(T1), 'T1w,', len(d), 'to segment')
