# CDMD demographics (MGH Connectome Diffusion Microstructure Dataset)

Compiled 2026-10-16 from the Tian et al. 2022 Data Descriptor (open access) and the figshare collection metadata.

## Summary-level information (available)

Source: Tian Q, et al., Sci Data 2022;9:7, doi:10.1038/s41597-021-01092-6 ("Participants" subsection of Methods; full text read via Europe PMC, PMC8766594).

| item | value | where |
|---|---|---|
| Participants | 26 healthy, cognitively normal adults | Methods, Participants |
| Age, whole cohort | range 22 to 72 y; mean 36.8, SD 14.6 y | same |
| Sex, whole cohort | 17 females, 9 males | same |
| Scan/rescan subset | 7 of 26 participants (sub_001 to sub_007, rescan same day after about 1 h rest) | same; Data Records |
| Age, rescan subset | range 22 to 72 y; mean 37.1, SD 18.4 y; 4 females (so 3 males) | same |
| Real-valued (phase-removed) diffusion data | sub_001 to sub_014 | Data Records |
| Scanner / protocol | MGH-USC 3T Connectome, 300 mT/m; Delta 19 and 49 ms; 8 gradient strengths 30 to 290 mT/m; 32 or 64 directions | Abstract / Methods |

Short source phrase: "22 to 72 years old, 36.8 +/- 14.6 years old, 17 females and 9 males" (Methods, Participants).

Note that 33 sessions in the CDMD (26 baseline + 7 rescan) correspond to 26 subjects; the sex/age summary above is per subject (n = 26), not per session.

## Per-subject age and sex: NOT available from the public sources checked

I could not find per-subject age or sex anywhere public. Checked:

1. **figshare collection 5315474** (`https://api.figshare.com/v2/collections/5315474`, doi 10.6084/m9.figshare.c.5315474.v1, published 2022-01-10): 34 articles (26 subjects, 7 rescans, 1 "Derivatives"). The collection description repeats only "26 healthy participants" with no age/sex. Each article (e.g. "MGH CDMD sub_001") has the generic description "MGH Connectome Diffusion Microstructure Dataset", no custom demographic field, no tags beyond the collection tags, and a single zip file (2 GB per subject; 7 GB derivatives). No participants table, README or CSV is attached to any article.
2. **Data Descriptor text** (Tian 2022): gives only the group summary quoted above. It contains no per-subject table. The descriptor refers to a "metadata record" (figshare doi 10.6084/m9.figshare.16910290, files `data.json` 3.5 kB and `metadata summary.csv` 0.2 kB). Its description says it holds "key characteristics about the data"; by size it cannot hold 26 rows of demographics, and I did not open it (the file host redirects to short-lived signed URLs). Treat as unchecked, very unlikely to contain per-subject age/sex.
3. **Local copy** (`data/subjects/cdmd/`): `participants.tsv` has a single row `sub-001  n/a  n/a`. The local `sub-001` DWI JSON sidecars contain no age/sex/patient fields. The original zip contains only `.delta` text files plus images (21 entries).
4. **Image headers** of the other zips (NIfTI/`.mgz`) were not opened; the Data Descriptor states T1 images were de-identified (face obscured), and DICOM-derived headers are not expected to carry age/sex. Not verified.

Consequently **no `demographics.csv` was written**: there is no per-subject data to put in it, and per-subject values must not be inferred. If per-subject ages are needed, the options are to ask the dataset authors (corresponding author listed in the Data Descriptor) or to use only the group summary above (n = 26, 22 to 72 y, 36.8 +/- 14.6 y, 17 F / 9 M).

## Caveats for the cohort comparison

* Age range 22 to 72 y with a mean of 36.8 y: cortical cell density and water content change with age, and the glial/neuronal composition differs between decades (Pelvig 2008 reports a 27% fall in oligodendrocyte number over adult life, abstract-level). The MADI II reference subject was a single 54-year-old male (MADI II p. 8).
* Sex: females are 65% of the cohort (17/26); stereology reports higher neocortical neuron and glial numbers in males (Pakkenberg & Gundersen 1997; Pelvig 2008, abstracts), which is a total-number difference, not necessarily a density difference.
