# L8: Perturbation experiments with known direction of change in V, rho, v_i, and exchange

**Status: partial.** The search tool hit rate limits after about 12 queries, so most of the list was not verified. Each source below is marked by how I read it:
- [search snippet only]: metadata and abstract fragments from search results, not the full text
- [unverified]: named in the brief or recalled from memory, not confirmed in this session

Items I could not confirm are listed at the end. Numbers marked [unverified] should not be used without checking the paper.

---

## 1. Verified sources

**S1. O'Shea JM, Williams SR, van Bruggen N, Gardner-Medwin AR. Apparent diffusion coefficient and MR relaxation during osmotic manipulation in isolated turtle cerebellum. Magn Reson Med 2000;44(3):427-432.** [search snippet only; preprint PDF at https://www.ucl.ac.uk/~ucgbarg/res/Mrm5.pdf]
- Setup: isolated turtle cerebellum superfused at 12-14 C, solutions at 50-200% normal osmolarity.
- Result: hypotonic solution lowers ADC and raises T2; hypertonic has the opposite effect. The authors read ADC as tracking the extracellular fraction. They also note that osmotic disturbance can change T2, which is not true of every swelling pathology.
- Inference for MADI: a clean V and ECS-fraction perturbation with a known sign, in a terminal preparation, with no blood flow. Exchange was not separated from V, and there was no multi-Delta data.

**S2. Bai R, Stewart C, Plenz D, Basser PJ. Assessing the sensitivity of diffusion MRI to detect neuronal activity directly. PNAS 2016;113(12):E1728-E1737. doi:10.1073/pnas.1519890113.** [search snippet only; ISMRM 2016 abstract 0631 at https://archive.ismrm.org/2016/0631.html]
- Model: organotypic rat cortex cultures (not hippocampal slices; the brief's description was not confirmed).
- Result: no correlation between diffusion MR and normal spontaneous activity. The study did find that diffusion MR may track pathological hyperexcitability (e.g. epilepsy-like states).
- The brief's claim that this paper used osmotic and ouabain manipulations was not confirmed. Treat it as unverified.
- Inference: useful as a negative result. Spontaneous activity alone is probably too small a perturbation for a MADI ground truth.

**S3. Abe Y, Tsurugizawa T, Le Bihan D. Water diffusion closely reveals neural activity status in rat brain loci affected by anesthesia. PLoS Biol 2017;15(4):e2001494. doi:10.1371/journal.pbio.2001494.** [search snippet only; PMC3710802 is the 2013 PNAS precursor]
- Result: ADC increased in specific anesthesia-affected loci (central medial thalamus), matching reduced LFP activity. Stimulating that thalamic locus woke the animals.
- Pharmacology: blocking neuronal swelling raised local ADC; hypotonic solution, which induces swelling, lowered it.
- Inference: an in vivo rat, single-session demonstration that swelling-related perturbations move ADC in a known direction. The Delta dependence was not reported in the snippet, so exchange cannot be assessed from it.

**S4. Lampinen B, et al. Time dependence in diffusion MRI predicts tissue outcome in ischemic stroke patients. Magn Reson Med 2021;86(2):754-764. doi:10.1002/mrm.28743. PMID 33755261.** [search snippet only; PMC8445077 is listed]
- Design: 5 non-reperfused patients, scanned at days 2, 9, and 100, with multiple diffusion times. Derived a "rate of kurtosis change" map, k.
- Result: positive k inside lesions at day 2 and day 9, read as evidence of diffusional exchange. High k predicted infarction on both days. Low ADC did not predict infarction.
- Inference: the only human result here that ties a multi-time kurtosis change to exchange in ischaemia. Five patients, so it is preliminary.

**S5. Xie L, Kang H, Xu Q, Chen MJ, Liao Y, Thiyagarajan M, et al. Sleep drives metabolite clearance from the adult brain. Science 2013;342(6156):373-377. doi:10.1126/science.1241224.** [search snippet only, plus secondary coverage]
- Result in live mice: interstitial space expanded by about 60% during natural sleep or anaesthesia. Clearance of tracers, including amyloid-beta, increased.
- Inference: the best-documented physiological ECS-fraction change. It is a mouse result. The ECS shift depends on state (sleep or anaesthesia) and does not isolate V from exchange.

**S6. Urushihata T, et al. Exploring cell membrane water exchange in aquaporin-4-deficient ischemic mouse brain using diffusion-weighted MRI. Eur Radiol Exp 2021;5(1) [volume and issue to check]. Related ISMRM 2021 abstract 4342 (https://archive.ismrm.org/2021/4342.html).** [search snippet only]
- Design: MCA occlusion in wild-type and AQP4 knockout mice. Multi-b, multi-diffusion-time DWI.
- Result: ischaemic tissue in knockouts has lower ADC than wild type. The fitted water-exchange time was about 2.5 times longer in knockouts. The effect reversed in contralateral tissue.
- Inference: a direct exchange-time perturbation with a known direction (AQP4 loss should slow exchange). The sign reversal means the effect is not a simple one-direction exchange effect.
- Note: the journal attribution in the brief (J Cereb Blood Flow Metab) was wrong. Search snippets list European Radiology Experimental.

**S7. Williamson N, Ravin R, Cai T, Falgairolle M, O'Donovan MJ, Basser PJ. Water exchange rates measure active transport and homeostasis in neural tissue. PNAS Nexus 2023;2(3):pgad056.** [search snippet only]
- Method: low-field, high-gradient diffusion exchange NMR (DEXSY-type) for exchange rate.
- Result from snippet: temperature and ouabain perturbations show that most water exchange is metabolically active and coupled to Na+/K+-ATPase.
- Tissue: a related ISMRM 2022 abstract reports Arrhenius activation energies that are higher in live than in fixed samples, which the snippets link to ATP-driven processes. The tissue in the PNAS Nexus paper is not fully confirmed here. The ISMRM 2022 abstract refers to spinal cord.
- A 2025 follow-up preprint by the same group uses osmotic and ionic perturbations. Data at Mendeley Data, doi:10.17632/rv3jmhb7wz.1. [search snippet only]
- Inference: the most direct evidence that exchange is actively driven and falls under ouabain. It is not a clinical-scanner or in vivo rat brain method, and it does not measure V or rho.

**S8. Abe-style context for osmotic perturbations.** Covered above (S1, S3).

---

## 2. Unverified items from the brief

These came up in the brief or from memory, and no search could confirm them:

- Buckley DL et al. 1999 (hippocampal slices, osmotic). [unverified]
- Bui JD et al. 1999 (osmotic and dMRI). [unverified]
- Jelescu IO et al. 2014 (swelling in vivo). [unverified]
- Flint J et al. 2009 (hippocampal slice activity and diffusion; cited in Bai 2016 per snippet). [unverified]
- Veech / Benveniste 1992 (ouabain reduces ADC, acute ischaemia). [unverified]
- Does MD, Parsons EC, Gore JC 2003 (OGSE, global ischaemia). [unverified]
- Lätt J et al. 2009 (diffusion time dependence in stroke). [unverified]
- Hui ES et al. 2012 (kurtosis in stroke). [unverified]
- Budde MD & Frank JA 2010 (neurite beading). [unverified]
- Debacker C, Djemai B, Ciobanu L, Tsurugizawa T, Le Bihan D. Diffusion MRI reveals in vivo and non-invasively changes in astrocyte function induced by an aquaporin-4 inhibitor. PLoS One 2020. Author list from memory. [unverified]
- Shepherd TM, Thelwall PE, Stanisz GJ, Blackband SJ. Aldehyde fixative solutions alter the water relaxation and diffusion properties of nervous tissue. MRM 2009. From memory. [unverified]
- Nunes D, Ianus A, Shemesh N 2019/2021; Olszowy & Jelescu 2021; Demiral SB et al. 2019; Obata T et al. 2018 (AQP4 and anti-Stokes Raman). [unverified]
- Schlegel 2026 (rat glioma MADI). [unverified]

---

## 3. Q1: Ranking for a single anaesthetised rat session (terminal allowed)

Scoring: (a) how well the true direction and size of change is known; (b) effect on the diffusion signal; (c) practical and ethical difficulty. Expected signs are for the perturbation relative to baseline.

| Rank | Intervention | Expected signs (V, rho, v_i, exchange k_io) | Known direction (a) | Effect size (b) | Difficulty and ethics (c) |
|---|---|---|---|---|---|
| 1 | Ex vivo slice or isolated tissue, hypo- vs hypertonic superfusion (S1) | V: up with hypotonic, down with hypertonic. rho: unchanged. v_i: follows V (hypotonic raises v_i). k_io: not known; probably changes with the swelling. | High for V and ECS sign (S1); low for exchange | Large: ADC and T2 move with osmolarity (S1) | Low. No live animal beyond the preparation. Needs a suitable slice or ex vivo preparation |
| 2 | Ouabain (Na+/K+-ATPase block), in vivo or ex vivo (S7, plus Benveniste/Bai [unverified]) | V: up (swelling). rho: unchanged. k_io: down, probably strongly (S7). | Medium-high for exchange sign (S7); magnitude not confirmed | Moderate to large | Moderate. Local infusion through a cannula under anaesthesia; terminal is acceptable |
| 3 | Terminal cardiac arrest, then immediate post-mortem scan (see Q2) | V: up. k_io: falls toward zero. ECS fraction: falls. ADC: falls. | Medium. Signs are reasonably certain; the time course is not | Large | Low-moderate. Terminal by design; the time course is hard to hold fixed |
| 4 | Temperature change in live or ex vivo tissue (S7) | V: unchanged. rho: unchanged. k_io: rises with temperature (Arrhenius; S7 ISMRM abstract [unverified in full]). D0: rises with temperature. | High for sign; the magnitude depends on D0 as well | Moderate; D changes too, which confounds the signal | Low. Works in ex vivo tissue; in vivo is harder |
| 5 | AQP4 knockout or inhibitor (S6; TGN-020 per Debacker [unverified]) | k_io: slower (S6 gave about 2.5x longer exchange time in ischaemic KO). V: unchanged. | Medium-high for direction; magnitude mouse only | Moderate | Moderate. Requires KO animals; in vivo rat inhibitor is harder |
| 6 | Ischaemia (MCA occlusion, global cardiac arrest, hypoxia) (S4, S6) | V: up. ECS: down. k_io: down. | Medium. Direction known; time course depends on model | Large | High. Survival surgery is a major ethics burden |
| 7 | Sleep or anaesthesia state (S5, S3) | ECS: up about 60% in sleep or anaesthesia in mice (S5). V: down. ADC: up in anaesthetised thalamus (S3). | Medium. ECS change is measured in mice (S5) | Moderate | Low-moderate. Anaesthetic choice confounds the result |
| 8 | Fixation (Shepherd 2009 [unverified]) | Changes everything; not a perturbation of a single parameter. | Low | Large but non-specific | Avoid as ground truth; it changes exchange in ways that are not known |
| 9 | Tumour treatment (apoptotic shrinkage) | V: down in treated tissue. rho: uncertain. | Low; the sign of exchange change is unknown | Variable | Moderate. Needs a model with known treatment effect. Not checked here |

**Best candidates for a MADI ground truth:** (1) ex vivo osmotic series, because it gives a known V and ECS sign in one preparation with no live-animal ethics burden. (2) Ouabain, because it selectively targets exchange. Ouabain is the only item here that moves exchange in a known direction without a large volume change, but its volume effect is also present, so the two are confounded. A combined osmotic-plus-ouabain design would separate them. That design is an inference from these sources, not something a source tested.

---

## 4. Q2: Alive to immediately post-mortem (first 10-60 minutes)

The search could not return numbers with verified citations for this question. The following are from memory and need checking before use.

- Active transport stops within minutes of circulatory arrest. Na+/K+-ATPase fails, Na+ and Cl- enter cells, and cells swell. [unverified]
- ECS volume falls sharply in the first minutes of ischaemia or anoxia (Hansen & Olsen 1980 type measurements, ECS fraction falling toward about 5%). [unverified]
- ADC falls substantially within minutes of ischaemia (Benveniste 1992 / Hossmann-type data), with the largest falls in the first 10-20 minutes. [unverified]
- Kurtosis and time-dependent diffusion would be expected to change as exchange slows and cells swell. No verified number is available.
- Exchange (k_io) should fall toward zero as ATP falls (inference from S7).

This is the main gap in the report. A verified answer needs a search for Hossmann, Benveniste, Hansen and Olsen, and post-mortem diffusion time series.

---

## 5. Q3: Which interventions were examined with multi-diffusion-time, exchange-sensitive dMRI

- **AQP4 knockout, ischaemia (S6):** yes. Multi-Delta and multi-b; exchange time fitted (about 2.5x longer in KO).
- **Stroke, time-dependent kurtosis (S4):** yes. Multi-time kurtosis rate of change; interpreted as exchange; 5 patients.
- **Ouabain and temperature, low-field DEXSY (S7):** exchange-sensitive, yes, but by diffusion exchange NMR, not clinical multi-Delta dMRI. Not a rat brain in vivo method as far as I can tell.
- **Osmotic (S1, S3):** single diffusion time in the snippets; no multi-Delta exchange analysis reported in the snippets. Treat as not examined for exchange.
- **Spontaneous activity (S2):** no exchange analysis reported.
- **Sleep and anaesthesia (S5):** ECS measured by other means in mice (tracer and fluorescence), not by exchange-sensitive dMRI from the snippets. Not confirmed for dMRI.
- **Post-mortem and cardiac arrest:** not confirmed in this session.
- **Fixation (Shepherd 2009 [unverified]):** single diffusion time expected; no exchange analysis.
- **Tumour treatment:** not checked.

---

## 6. Practical notes for MADI ground truth

- Osmotic series ex vivo (S1) gives a V sign with the least ethics burden. It has no multi-Delta data, so it does not test k_io yet.
- Ouabain (S7) moves exchange down in a known direction. Its volume effect confounds V, so pair it with a control.
- Temperature (S7) changes exchange with no change in V or rho, but D0 also changes. A D0 correction is needed.
- AQP4 KO (S6) gives a direct exchange-time effect with a known sign. Its reversal in contralateral tissue is a warning that a single-direction model may be too simple.
- The Lampinen kurtosis-rate measure (S4) is a candidate observable for k_io, but it was from 5 patients and is not validated against a known perturbation.

## 7. Items not confirmed

- All Q2 numbers, and the exact magnitude of the Arrhenius effect.
- Buckley 1999, Bui 1999, Jelescu 2014, Does 2003, Lätt 2009, Hui 2012, Budde & Frank 2010, Veech/Benveniste 1992, Debacker 2020, Shepherd 2009, Nunes/Ianus/Shemesh, Demiral 2019, Obata 2018, Schlegel 2026.
- Bai 2016's osmotic and ouabain claims (not supported by the abstract snippet; the paper used organotypic cortex and found no normal-activity effect).
- Williamson 2023's tissue type and exact numbers.
- Urushihata 2021 volume and issue number.

Re-run the searches for the unverified items (rate limit reached this turn) before citing any of them.
