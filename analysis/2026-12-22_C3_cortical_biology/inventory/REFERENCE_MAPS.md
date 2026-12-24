# Reference-map inventory

Exact URLs, sizes and hashes: `downloads_manifest.csv` (44 files, 197 MB, stored untracked in `data/external/c3_reference_maps/`).
BigBrainWarp, CBIG, ggsegDKT and ENIGMA files are pinned to commits; the eight neuromaps map files and two atlas archives match the publisher's md5.
BigBrain spheres come from an unversioned FTP directory, so their recorded sha256 is the only pin.

| Role | Map | What was measured | What it is NOT | Sample | Source |
|---|---|---|---|---|---|
| **H1a** (primary) | Layer IV fraction = layer IV / total thickness | Layer boundaries placed by a neural network on 3D cell-stained histology | Not a cell count or density. The network gives *every* region a layer IV, so agranular M1 has a non-zero value (0.067) | **1 donor** | Wagstyl 2020, 10.1371/journal.pbio.3000678, via BigBrainWarp |
| **H1b** (primary) | Staining darkness = -(mean of 50 depth samples) | Optical intensity of the cell-body stain, a proxy for packing x soma size | Not cell density; cannot separate many small somata from fewer large ones; section-wise staining artefacts possible | **1 donor** (same) | Paquola 2021, 10.7554/eLife.70119 |
| **H2** (primary) | T1w/T2w ratio | MRI contrast ratio, myelin-sensitive | Not myelin content; also responds to iron, water and transmit field. I have not verified which bias correction this group map had | HCP S1200 group map | Glasser & Van Essen 2011, 10.1523/JNEUROSCI.2180-11.2011, via neuromaps |
| **H3** (primary) | Functional-connectivity gradient 1 (low = sensorimotor/visual, high = default-mode) | Leading axis of connectivity similarity | Not microstructure; units arbitrary | Group map | Margulies 2016, 10.1073/pnas.1608282113, via neuromaps |
| **H4** (nuisance) | Cortical thickness | MRI surface distance | Not the participants' own thickness | HCP S1200 group map | neuromaps |
| **H4** (nuisance) | Mean curvature | Computed here on the fsaverage mid-surface | A smoothed group surface understates real folding | fsaverage | neuromaps atlas |
| Descriptive | Hist_G1/G2, layer I-VI thickness, sulcal depth, von Economo classes | See sources | Hist_G is a similarity axis, not density | - | BigBrainWarp, ENIGMA |
| Descriptive only | Sensorimotor-association axis | Composite of many maps | **Not independent of H2/H3**; never used as a test | - | Sydnor 2021 via neuromaps |

No whole-cortex human map of true neuronal density was found in the sources searched, so "cellular packing" is tested only through proxies.

**Sign check.** Raw BigBrain profile values are highest (palest) at the surface, in cell-poor layer I: high = pale. H1b is therefore negated.

## Mapping to the datasets' parcellations

| | CDMD (C1) | ds008771 (C2) |
|---|---|---|
| Segmentation named in the repo's metadata | `aparc+aseg` -> DK, 34 regions/hemisphere | `dktaparcaseg` -> DKT, 31 regions/hemisphere |
| Labels used here | fsaverage `aparc.annot` (CBIG copy) | fsaverage5 `aparc.DKTatlas.annot` (ggsegDKT copy), upsampled by nearest vertex |

- BigBrain -> fsaverage: barycentric on the published MSM spheres. My resampler reproduces BigBrainWarp's own Hist_G1/G2 output at r = 1.000000.
- fsLR-32k -> fsaverage-164k: barycentric on neuromaps' fsLR-in-fsaverage sphere.
- Medial wall and zero-filled BigBrain vertices are excluded *before* averaging. Lowest layer IV coverage: isthmus cingulate 71%, caudal anterior cingulate 88%.
- Means are weighted by vertex area. DKT upsampling cost, tested on DK where both densities exist: parcel values agree at r >= 0.997 (curvature 0.974).
- DK and DKT share names but not territory. DKT has no bankssts, frontal pole or temporal pole; pars orbitalis overlaps only 0.59 (Dice), rostral middle frontal 0.77, entorhinal 0.78.
- Parcels are not areas: `pericalcarine` approximates V1, `precentral` includes premotor cortex, `postcentral` mixes areas 3/1/2, `transversetemporal` approximates A1.
- Datasets used volumetric labels in each participant's own space; the references use a template surface. That mismatch is not measurable here.
