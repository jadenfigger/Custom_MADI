"""Register all user-uploaded papers into docs/literature/catalog.json and batch-extract."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CAT_PATH = REPO / "docs" / "literature" / "catalog.json"

UPDATES_AND_NEW = [
    # Updated existing catalog entries now backed by uploaded publisher PDFs + SI
    {
        "paper_id": "mezzano_2026_cdmd_gm_benchmark",
        "cluster": "C_GM_Models_and_Benchmarks",
        "priority": "P0",
        "title": "Comparative Systematic Analysis of Gray Matter Biophysical Models on a Public Dataset",
        "authors": "Mezzano S, Uhl Q, Pavan T, Nguyen-Duc J, Lee H, Huang SY, Jelescu IO",
        "year": 2026,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.70507",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/mezzano_2026_cdmd_gm_benchmark.pdf",
            "docs/papers/uploads/mezzano_2026_cdmd_gm_benchmark_SI.pdf",
        ],
        "relevance": "26-subject CDMD systematic benchmark of NEXI, SMEX, SANDI, and SANDIX across ROI and voxelwise pipelines.",
    },
    {
        "paper_id": "williamson_2025_passive_bilayer_exchange",
        "cluster": "A_MADI_Core_and_Physiology",
        "priority": "P0",
        "title": "Steady-state water exchange in neural tissue is primarily passive and through the phospholipid bilayer",
        "authors": "Williamson NH, Ravin R, Cai TX, Rey JA, Basser PJ",
        "year": 2025,
        "venue": "bioRxiv",
        "doi": "10.1101/2024.12.12.628254",
        "biorxiv_doi": "10.1101/2024.12.12.628254",
        "canonical_type": "preprint",
        "local_files": ["docs/papers/uploads/williamson_2025_passive_bilayer_exchange.pdf"],
        "relevance": "DEXSY demonstration that steady-state neural transmembrane water exchange is passive across the lipid bilayer plus geometric exchange.",
    },
    {
        "paper_id": "williamson_2023_active_water_exchange",
        "cluster": "A_MADI_Core_and_Physiology",
        "priority": "P1",
        "title": "Water exchange rates measure active transport and homeostasis in neural tissue",
        "authors": "Williamson NH, Ravin R, Cai TX, Falgairolle M, O'Donovan MJ, Basser PJ",
        "year": 2023,
        "venue": "PNAS Nexus",
        "doi": "10.1093/pnasnexus/pgad056",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/williamson_2023_active_water_exchange.pdf",
            "docs/papers/uploads/williamson_2023_active_water_exchange_SI.pdf",
        ],
        "relevance": "2023 DEXSY study linking water exchange rates to active transport and homeostasis in neonatal mouse spinal cord.",
    },
    {
        "paper_id": "dong_2025_sandix_high_gradient",
        "cluster": "C_GM_Models_and_Benchmarks",
        "priority": "P1",
        "title": "In vivo cortical microstructure mapping using high-gradient diffusion MRI accounting for intercompartmental water exchange effects",
        "authors": "Dong T, Lee HH, Zang H, Lee H, Tian Q, Wan L, Fan Q, Huang SY",
        "year": 2025,
        "venue": "NeuroImage",
        "doi": "10.1016/j.neuroimage.2025.121258",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/dong_2025_sandix_high_gradient.pdf",
            "docs/papers/uploads/dong_2025_sandix_high_gradient_SI.docx",
        ],
        "relevance": "High-gradient human cortical SANDIX study (~25 ms exchange time under 15-150 ms bounds).",
    },
    {
        "paper_id": "chakwizira_2023_fwf_human_brain_neuroimage",
        "cluster": "B_2026_Geometric_Exchange_and_Restriction",
        "priority": "P0",
        "title": "Diffusion MRI with free gradient waveforms on a high-performance gradient system: Probing restriction and exchange in the human brain",
        "authors": "Chakwizira A, Zhu A, Foo T, Westin CF, Szczepankiewicz F, Nilsson M",
        "year": 2023,
        "venue": "NeuroImage",
        "doi": "10.1016/j.neuroimage.2023.120409",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/chakwizira_2023_fwf_human_brain_neuroimage.pdf",
            "docs/papers/uploads/chakwizira_2023_fwf_human_brain_neuroimage_SI.docx",
        ],
        "relevance": "In vivo human brain 200 mT/m & 80 mT/m free-gradient-waveform (FWF) ResEx mapping of restriction and slow cerebral/cerebellar GM exchange.",
    },
    {
        "paper_id": "jelescu_2022_nexi",
        "cluster": "C_GM_Models_and_Benchmarks",
        "priority": "P0",
        "title": "Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange",
        "authors": "Jelescu IO, de Skowronski A, Geffroy F, Palombo M, Novikov DS",
        "year": 2022,
        "venue": "NeuroImage",
        "doi": "10.1016/j.neuroimage.2022.119277",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Novikov_2022.pdf"],
        "relevance": "Foundational published NEXI paper (anisotropic Kärger sticks + isotropic ECS).",
    },
    {
        "paper_id": "novikov_2019_microstructure_theory",
        "cluster": "D_Identifiability_Sloppiness_and_Inference",
        "priority": "P0",
        "title": "Quantifying brain microstructure with diffusion MRI: Theory and parameter estimation",
        "authors": "Novikov DS, Fieremans E, Jespersen SN, Kiselev VG",
        "year": 2019,
        "venue": "NMR in Biomedicine",
        "doi": "10.1002/nbm.3998",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Novikov_2019.pdf"],
        "relevance": "Foundational 53-page review of effective-medium coarse-graining, universality classes, and parameter degeneracy in dMRI.",
    },
    # Corrected DOIs for OA PMC fetch
    {
        "paper_id": "jiang_2024_multite_impulsed",
        "cluster": "E_Wildcards_Relaxation_FSE_and_Numerics",
        "priority": "P1",
        "title": "Joint estimation of compartment-specific T2 relaxation and tumor microstructure using multi-TE IMPULSED MRI",
        "authors": "Jiang X, Harkins KD, Xie J, Wang J, Zu Z, Gore JC, Xu J",
        "year": 2024,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.30254",
        "pmid": "39164611",
        "pmcid": "PMC11518654",
        "canonical_type": "published_journal",
        "local_files": [],
        "relevance": "Multi-TE IMPULSED cytometry proving TE/compartmental T2 shifts apparent volume fractions while leaving inferred cell size nearly invariant.",
    },
    {
        "paper_id": "lee_hargreaves_2022_dw_fse_phase",
        "cluster": "E_Wildcards_Relaxation_FSE_and_Numerics",
        "priority": "P1",
        "title": "A joint linear reconstruction for multishot diffusion weighted non-Carr-Purcell-Meiboom-Gill fast spin echo with full signal",
        "authors": "Lee PK, Hargreaves BA",
        "year": 2022,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.29393",
        "pmcid": "PMC9732866",
        "canonical_type": "published_journal",
        "local_files": [],
        "relevance": "Modern EPG & per-shot/per-echo phase forward model for multishot non-CPMG DW-FSE reconstruction (Rat FSE wildcard).",
    },
    {
        "paper_id": "farooq_lenglet_2026_dmri_design",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P1",
        "title": "Diffusion MRI experimental design optimization for microstructure imaging",
        "authors": "Farooq H, Chen Y, Rasool G, Georgiou T, Lenglet C",
        "year": 2026,
        "venue": "Communications Biology",
        "doi": "10.1038/s42003-026-10256-2",
        "canonical_type": "published_journal",
        "local_files": [],
        "extra_local_supplements": ["docs/papers/uploads/Lenglet_SI_2026.pdf"],
        "relevance": "2026 dMRI experimental design optimization for microstructure imaging (paired with uploaded 27-page Supplementary Information).",
    },
    # User-collected Experiment Design, CRLB/FIM, Sloppy Models & Microstructure Validation
    {
        "paper_id": "alexander_2008_dmri_experiment_design",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P1",
        "title": "A General Framework for Experiment Design in Diffusion MRI and Its Application in Measuring Direct Tissue-Microstructure Features",
        "authors": "Alexander DC",
        "year": 2008,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.21646",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Alexander_2008.pdf"],
        "relevance": "Foundational Cramér-Rao / Fisher experiment-design optimization framework for orientationally unknown dMRI microstructure (ActiveAx lineage).",
    },
    {
        "paper_id": "brihuega_moreno_2003_crlb_diffusion",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P2",
        "title": "Optimization of Diffusion Measurements Using Cramer-Rao Lower Bound Theory and Its Application to Articular Cartilage",
        "authors": "Brihuega-Moreno O, Heese FP, Hall LD",
        "year": 2003,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.10628",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Brihuega-Moreno_2003.pdf"],
        "relevance": "Early analytical CRLB b-value optimization for diffusion MRI parameter precision.",
    },
    {
        "paper_id": "poot_2009_optimal_design_dki",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P1",
        "title": "Optimal experimental design for Diffusion Kurtosis Imaging",
        "authors": "Poot DHJ, den Dekker AJ, Achten E, Verhoye M, Sijbers J",
        "year": 2010,
        "venue": "IEEE Transactions on Medical Imaging",
        "doi": "10.1109/TMI.2009.2037915",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Poot_2009.pdf"],
        "relevance": "Rician-likelihood Fisher Information Matrix & CRLB experimental design optimization for DKI.",
    },
    {
        "paper_id": "caan_2010_crossing_fibers_crlb",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P2",
        "title": "Estimation of Diffusion Properties in Crossing Fiber Bundles",
        "authors": "Caan MWA, Khedoe HG, Poot DHJ, den Dekker AJ, Olabarriaga SD, Grimbergen KA, van Vliet LJ, Vos FM",
        "year": 2010,
        "venue": "IEEE Transactions on Medical Imaging",
        "doi": "10.1109/TMI.2010.2049577",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Caan_2010.pdf"],
        "relevance": "CRLB identifiability, b-value optimization, and regularized parameter estimation in multi-compartment crossing fibers.",
    },
    {
        "paper_id": "coelho_2019_oed_multidimensional_dmri",
        "cluster": "F_Experiment_Design_FIM_and_CRLB",
        "priority": "P1",
        "title": "Optimal Experimental Design for Biophysical Modelling in Multidimensional Diffusion MRI",
        "authors": "Coelho S, Pozo JM, Jespersen SN, Frangi AF",
        "year": 2019,
        "venue": "IPMI 2019 (LNCS)",
        "doi": "10.1007/978-3-030-20351-1_48",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Coelho_2019.pdf"],
        "relevance": "CRLB optimal experimental design demonstrating how LTE+STE multidimensional encoding lifts Standard Model degeneracy.",
    },
    {
        "paper_id": "sethna_2024_sloppy_models_info_geometry",
        "cluster": "D_Identifiability_Sloppiness_and_Inference",
        "priority": "P0",
        "title": "Sloppy Models, Information Geometry, and Emergent Simplicity",
        "authors": "Sethna JP",
        "year": 2024,
        "venue": "Cornell University Monograph",
        "doi": None,
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/FIM-CRLB_Sethna_2024.pdf"],
        "relevance": "Comprehensive 71-page monograph by James Sethna on sloppy-model Fisher eigenvalue hierarchies, hyperribbon manifolds, boundary coarse-graining, and Bayesian priors.",
    },
    {
        "paper_id": "jelescu_budde_2017_wm_model_validation",
        "cluster": "D_Identifiability_Sloppiness_and_Inference",
        "priority": "P1",
        "title": "Design and Validation of Diffusion MRI Models of White Matter",
        "authors": "Jelescu IO, Budde MD",
        "year": 2017,
        "venue": "Frontiers in Physics",
        "doi": "10.3389/fphy.2017.00061",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Budde_2017.pdf"],
        "relevance": "Foundational review of dMRI biophysical model degeneracy, histological validation pitfalls, and constraint bias.",
    },
    {
        "paper_id": "westin_nilsson_2016_qti",
        "cluster": "B_2026_Geometric_Exchange_and_Restriction",
        "priority": "P1",
        "title": "Q-space trajectory imaging for multidimensional diffusion MRI of the human brain",
        "authors": "Westin CF, Knutsson H, Pasternak O, Szczepankiewicz F, Ozarslan E, van Westen D, Mattisson C, Bogren M, O'Donnell L, Kubicki M, Topgaard D, Nilsson M",
        "year": 2016,
        "venue": "NeuroImage",
        "doi": "10.1016/j.neuroimage.2016.02.039",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Nilsson_2016.pdf"],
        "relevance": "Foundational Q-space trajectory imaging (QTI) b-tensor encoding and diffusion-tensor distribution cumulant framework.",
    },
    # Restricted-Diffusion & Finite-Pulse Porous-Media Physics (Mitra-Sen-Latour-Halperin)
    {
        "paper_id": "mitra_sen_1992_prb_pore_surface_relaxation",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P1",
        "title": "Effects of microgeometry and surface relaxation on NMR pulsed-field-gradient experiments: Simple pore geometries",
        "authors": "Mitra PP, Sen PN",
        "year": 1992,
        "venue": "Physical Review B",
        "doi": "10.1103/PhysRevB.45.143",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Mitra_45-1_1992.pdf"],
        "relevance": "Exact and asymptotic PFG magnetization derivations under restricted pore microgeometry and Robin boundary surface relaxation.",
    },
    {
        "paper_id": "mitra_1992_prl_diffusion_propagator",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P1",
        "title": "Diffusion Propagator as a Probe of the Structure of Porous Media",
        "authors": "Mitra PP, Sen PN, Schwartz LM, Le Doussal P",
        "year": 1992,
        "venue": "Physical Review Letters",
        "doi": "10.1103/PhysRevLett.68.3555",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/mitra_1992.pdf"],
        "relevance": "Foundational short-time sqrt(D0*t)*S/V diffusion expansion and return-to-origin propagator in porous media.",
    },
    {
        "paper_id": "mitra_1993_prb_short_time_diffusion",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P1",
        "title": "Short-time behavior of the diffusion coefficient as a geometrical probe of porous media",
        "authors": "Mitra PP, Sen PN, Schwartz LM",
        "year": 1993,
        "venue": "Physical Review B",
        "doi": "10.1103/PhysRevB.47.8565",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/mitra_1993.pdf"],
        "relevance": "Full derivation of short-time D(t)/D0 expansion including S/V, mean curvature, surface relaxivity/permeability, and PFG timing effects.",
    },
    {
        "paper_id": "latour_1993_time_dependent_diffusion_sv",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P1",
        "title": "Time-Dependent Diffusion Coefficient of Fluids in Porous Media as a Probe of Surface-to-Volume Ratio",
        "authors": "Latour LL, Mitra PP, Kleinberg RL, Sotak CH",
        "year": 1993,
        "venue": "Journal of Magnetic Resonance, Series A",
        "doi": "10.1006/jmra.1993.1056",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Latour_1993.pdf"],
        "scanned_pdf": True,
        "relevance": "Experimental validation & Padé interpolation of short-to-long-time D(t), finite-pulse effective time correction, S/V, and tortuosity.",
    },
    {
        "paper_id": "mitra_halperin_1995_finite_pulse_com",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P0",
        "title": "Effects of Finite Gradient-Pulse Widths in Pulsed-Field-Gradient Diffusion Measurements",
        "authors": "Mitra PP, Halperin BI",
        "year": 1995,
        "venue": "Journal of Magnetic Resonance, Series A",
        "doi": "10.1006/jmra.1995.1060",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/mitra_1995.pdf"],
        "scanned_pdf": True,
        "relevance": "Center-of-mass (COM) propagator theory proving finite pulse duration delta makes isolated pores appear smaller and modifies return-to-origin probability in isolated vs connected pores.",
    },
    {
        "paper_id": "zielinski_sen_2003_finite_pulse_connected_pores",
        "cluster": "G_Porous_Media_and_Finite_Pulse_Physics",
        "priority": "P1",
        "title": "Effects of finite-width pulses in the pulsed-field gradient measurement of the diffusion coefficient in connected porous media",
        "authors": "Zielinski LJ, Sen PN",
        "year": 2003,
        "venue": "Journal of Magnetic Resonance",
        "doi": "10.1016/j.jmr.2003.08.004",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/ZielinksiSen2003.pdf"],
        "relevance": "Analytical finite-pulse PFG apparent diffusivity D_app(delta, Delta) in connected porous media across short- and long-time regimes.",
    },
    # EPG, Spin Echoes & Fast Spin-Echo DWI (FSE-DWI) Physics
    {
        "paper_id": "hennig_1991_echoes_part1",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P1",
        "title": "Echoes—How to Generate, Recognize, Use or Avoid Them in MR-Imaging Sequences. Part I: Fundamental and Not So Fundamental Properties of Spin Echoes",
        "authors": "Hennig J",
        "year": 1991,
        "venue": "Concepts in Magnetic Resonance",
        "doi": "10.1002/cmr.1820030302",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/Hennig_Echoes -How to Generate, Recognize, Use or Avoid Them in MR-Imaging Sequences Part I.pdf"
        ],
        "relevance": "Foundational phase-graph theory of primary, stimulated, and higher-order echoes in multi-pulse spin-echo trains.",
    },
    {
        "paper_id": "hennig_1991_echoes_part2",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P1",
        "title": "Echoes—How to Generate, Recognize, Use or Avoid Them in MR-Imaging Sequences. Part II: Echoes in Imaging Sequences",
        "authors": "Hennig J",
        "year": 1991,
        "venue": "Concepts in Magnetic Resonance",
        "doi": "10.1002/cmr.1820030402",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/Hennig_Echoes -How to Generate, Recognize, Use or Avoid Them in MR-Imaging Sequences Part II.pdf"
        ],
        "relevance": "Phase encoding, k-space echo interference, spurious pathways, and CPMG conditions in RARE/FSE imaging sequences.",
    },
    {
        "paper_id": "weigel_2015_extended_phase_graphs",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P0",
        "title": "Extended Phase Graphs: Dephasing, RF Pulses, and Echoes - Pure and Simple",
        "authors": "Weigel M",
        "year": 2015,
        "venue": "Journal of Magnetic Resonance Imaging",
        "doi": "10.1002/jmri.24619",
        "canonical_type": "published_journal",
        "local_files": [
            "docs/papers/uploads/Weigel_2014_Extended phase graphs  Dephasing  RF pulses  and echoes ‐ pure and simple.pdf"
        ],
        "relevance": "Definitive 30-page Extended Phase Graph (EPG) formulation including diffusion operator D(b,k), CPMG vs non-CPMG phase errors, and echo-train k-space weighting.",
    },
    {
        "paper_id": "beaulieu_1993_dw_fse_microscopy",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P1",
        "title": "Diffusion-Weighted MR Microscopy with Fast Spin-Echo",
        "authors": "Beaulieu CF, Zhou X, Cofer GP, Johnson GA",
        "year": 1993,
        "venue": "Magnetic Resonance in Medicine",
        "doi": "10.1002/mrm.1910300208",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Beaulieu_1993.pdf"],
        "relevance": "High-field rodent DW-FSE microscopy design, CPMG phase violations from diffusion eddy currents, and phantom/rat validation.",
    },
    {
        "paper_id": "zhou_1993_fse_ringing_blurring",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P2",
        "title": "Reduction of ringing and blurring artifacts in fast spin echo imaging",
        "authors": "Zhou X, Liang ZP, Cofer GP, Beaulieu CF, Suddarth SA, Johnson GA",
        "year": 1993,
        "venue": "Journal of Magnetic Resonance Imaging",
        "doi": "10.1002/jmri.1880030518",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Zhou_1993.pdf"],
        "relevance": "k-space echo amplitude/phase discontinuity PSF ringing, ghosting, and blurring along the phase-encode axis in FSE.",
    },
    {
        "paper_id": "brockstedt_stahlberg_1998_fse_adc",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P1",
        "title": "Quantitative diffusion coefficient maps using fast spin-echo MRI",
        "authors": "Brockstedt S, Thomsen C, Wirestam R, Holtas S, Stahlberg F",
        "year": 1998,
        "venue": "Magnetic Resonance Imaging",
        "doi": "10.1016/S0730-725X(98)00002-2",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/Stahlberg_1998.pdf"],
        "relevance": "Quantitative ADC accuracy, cross-terms between diffusion/imaging/crusher gradients, and phase-error artifacts in DW-FSE.",
    },
    {
        "paper_id": "dietrich_2009_dwi_bone_marrow_fse",
        "cluster": "H_FSE_Echo_Phase_and_EPG_Physics",
        "priority": "P2",
        "title": "Diffusion-weighted imaging of bone marrow",
        "authors": "Dietrich O, Biffar A, Reiser MF, Baur-Melnyk A",
        "year": 2009,
        "venue": "European Journal of Radiology (Author Preprint)",
        "doi": "10.1016/j.ejrad.2008.03.043",
        "canonical_type": "published_journal",
        "local_files": ["docs/papers/uploads/SMR_2009_Dietrich_DWIBoneMarrow_preprint (2).pdf"],
        "relevance": "Comparative sequence physics of DW-EPI, DW-FSE/RARE (non-CPMG phase cancellation, SPLICE, PROPELLER), SE, STEAM, and SSFP.",
    },
]


def main() -> int:
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    by_id = {p["paper_id"]: p for p in cat["papers"]}
    for item in UPDATES_AND_NEW:
        pid = item["paper_id"]
        if pid in by_id:
            by_id[pid].update(item)
        else:
            cat["papers"].append(item)
            by_id[pid] = item
    CAT_PATH.write_text(json.dumps(cat, indent=2), encoding="utf-8")

    # Run offline lit_verify_extract on every non-scanned local uploaded paper
    ok_ids = []
    bad_ids = []
    for item in UPDATES_AND_NEW:
        pid = item["paper_id"]
        if item.get("scanned_pdf") or not item.get("local_files"):
            continue
        # Remove stale fetch_status.json if present so local_files take precedence
        st_path = REPO / "docs" / "papers" / "raw_fetched" / pid / "fetch_status.json"
        if st_path.exists():
            st_path.unlink()
        proc = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "lit_verify_extract.py"), pid],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            res = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            res = {"verdict": "PARSE_ERR", "raw": proc.stdout[-200:]}
        if res.get("eligible_for_distillation"):
            ok_ids.append((pid, res.get("word_count")))
        else:
            bad_ids.append((pid, res))

    print("EXTRACTED_ELIGIBLE:", len(ok_ids))
    for pid, wc in ok_ids:
        print(f"  OK {pid}: {wc} words")
    print("NEEDS_ATTENTION:", len(bad_ids))
    for pid, res in bad_ids:
        print(f"  ATTN {pid}: {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
