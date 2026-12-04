# Phase 1 preflight

Required libraries, C2 prepared maps and anatomical segmentation, and the 21 requested CDMD subject/session directories contain inputs. See inputs.csv for file inventory and metrics.json for hardware and gate results.

The C2 mag-none maps are `analysis/post_abstract_strategy/work/c2pre_sub-01_maps.npz`. The anatomical segmentation is `analysis/post_abstract_strategy/work/c2_sub01_harmonized/sub-01_tissue_seg.nii.gz`; label 2 is cortical GM, label 5 deep WM, per `analysis/post_abstract_strategy/probes/c2_sub01_prep_harmonized.py`. QC reports 42,655 and 22,302 voxels respectively.

Both CUDA availability flags were true. Source inspection found fit_s0 handling in both fitters, but this preflight did not establish numerical correctness. Part-real NIfTI presence was checked per session, not full protocol or ROI completeness.

The universal NPZ members are stored uncompressed, but NumPy NPZ mmap_mode does not memory-map members. With only about 8.31 GB available at the hardware check, stream or selectively extract/map needed members and avoid loading the 5.27 GB metadata array. Shared free disk was about 40.8 GB and may change.
