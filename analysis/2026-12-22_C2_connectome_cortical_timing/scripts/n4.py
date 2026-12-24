"""N4 bias correction of a T1w image (SimpleITK defaults, Otsu mask, 4x shrink). Usage: python -I -B n4.py <in> <out>"""
import sys, SimpleITK as sitk
i = sitk.ReadImage(sys.argv[1], sitk.sitkFloat32); m = sitk.OtsuThreshold(i, 0, 1, 200); f = sitk.N4BiasFieldCorrectionImageFilter(); f.SetNumberOfThreads(4)
f.Execute(sitk.Shrink(i, [4] * 3), sitk.Shrink(m, [4] * 3)); sitk.WriteImage(i / sitk.Exp(f.GetLogBiasFieldAsImage(i)), sys.argv[2])
