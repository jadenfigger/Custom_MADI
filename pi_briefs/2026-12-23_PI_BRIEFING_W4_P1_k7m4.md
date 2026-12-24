# Independent PI briefing: W4 (visual cortex) and P1 (head position)

**Date:** 2026-12-23 · **Evidence status:** Class 2 (exploratory). Nothing promotes a claim, edits the decision record, or authorizes scanning.

---

## 1. Bottom line

1. **Neither line earned advancement or a kill.** Both tests ran once against locked plans, matched my independent recomputation to machine precision, and landed in **revise**.
2. **Visual cortex (W4) repeated on average, but failed specificity.** Across 133 new people scanned in the opposite order, visual cortex sat +0.023 (~2.3%) above its starting-signal and myelin trend, yet upper visual cortex was weak and 14% of random four-region patches sat as high. *Confidence:* medium that the raw average repeats; low that it is visual-specific biology.
3. **Head position without learning (P1) was inconclusive.** In seven same-day rescans, the slope matched expectation (+0.73 vs. +0.72), but wide scatter left the interval crossing zero (−0.26 to +1.72) and diffusivity jumped +1.75% near the scanner's centre. *Confidence:* low that P1 confirms the confound; high that seven rescans cannot settle it.
4. **Action needed:** Approve one local eddy-current diagnostic on existing W4 scans (with a hard kill rule); pause P1 without re-mining its seven rescans; keep the scanning hold.

| Test | Question | Main preregistered result (95% interval) | Frozen outcome | My verdict |
|---|---|---|---|---|
| **W4** (133 people, 18→30 ms) | Visual loss below trend? | Joint excess **+0.023** (+0.020 to +0.026); 116/133 > 0; spatial null **p = 0.14**; cuneus **+0.010** (+0.006 to +0.013) | **Row 4** (lower visual only; not killed); spatial null failed → **Revise** | **Revise** (Row 4 is a threshold quirk; between-run and amplitude artifacts are the barrier) |
| **P1** (7 rescans, no learning) | Diffusivity slope on coil error? | Pooled slope **+0.73** (−0.26 to +1.72; expected 0.72, full 1); isocentre **+1.75%** (+0.13% to +3.36%, failed) | **Outcome 3: Inconclusive** → **Revise** | **Revise** (rule properly blocked overclaiming; 1–3% baseline offsets are the key lesson) |

---

## 2. Plain-English primer

**Diffusion time, b-value, and trends (W4).** Diffusion magnetic resonance imaging (MRI) uses magnetic gradients to sense water motion. The **b-value** sets diffusion sensitivity; **diffusion time** is how long water moves (milliseconds, ms). At fixed b-value, longer diffusion times pit **exchange** (water crossing membranes, lowering signal) against **restriction** (water trapped in cells, keeping signal higher). In **W4**—using the Welsh Advanced Neuroimaging Database (WAND)—a line across each person's 27 non-visual regions predicts 18-to-30 ms log-signal change from **starting signal** (18 ms signal, testing two-tissue mixing) and a **group myelin map** (a T1-weighted-to-T2-weighted ratio sensitive to fibre insulation). **Visual excess** is how far four visual regions sit above that line (+0.023 ≈ 2.3% less loss). A **spatial null** rotates that four-region patch across the cortical sphere 2,000 times to check whether random compact patches sit as high.

**Mean diffusivity and gradient nonlinearity (P1).** **Mean diffusivity (MD)** is the average water spreading rate, fitted from signal decay as b-value rises from zero. On ultra-strong gradient scanners, gradients weaken away from the magnet's centre (**isocentre**)—**gradient nonlinearity**. Warping image shape without correcting local b-values lowers true b-value off-centre, making MD look lower in unchanged tissue. **P1** checks seven same-day rescans from the Connectome Diffusion Microstructure Dataset (CDMD) to test whether repositioning without learning reproduces the slope from our motor-learning re-analysis (L1). Because one person moved farthest (~47% of weight), the pooled slope has only **2.67 effective degrees of freedom** (like three independent observations).

---

## 3. Independent audit of W4 and P1

### 3.1 W4: visual cortex at two diffusion times

**Integrity.** All locked SHA-256 fingerprints (plan, code, three inputs) match the pre-run lock; your approval (including instructions on kill-rule reach and gradient error) precedes the single run. Disclosed minor exposure (one value plus two-person pilot tissue medians) changed nothing (dropping both pilot people gives +0.0233 vs. +0.0231). Exploratory checks stay separate.

**Preregistered results (recomputed independently, 133 people).** Every number reproduced to machine precision:
- **Primary excess** (corrected for the **Rician noise floor**, which biases noisy magnitude signals upward): **+0.0231** (+0.0198 to +0.0264; 116/133 > 0)—three-quarters of the +0.029 expected from our seven-person Connectome 2.0 study (C2).
- **Predictors and regions:** Starting signal alone +0.0325; myelin alone +0.0267; personal myelin (bound pool fraction, weak in Stage A) +0.0307 (121 people). Lateral occipital (+0.0298), pericalcarine (+0.0290), and lower visual (lingual, +0.0236) sit high; upper visual (cuneus) sits under half as high (**+0.0098**, +0.0062 to +0.0135; lingual minus cuneus **+0.0137**, +0.0091 to +0.0183). Touch, motor, and auditory cortex sit negative (−0.008, −0.003, −0.011).
- **Sensitivities and null:** Independent starting signal +0.0229; white-matter fraction +0.0318; uncorrected magnitude signal −23% (+0.0177); isocentre distance −19% (**+0.0188**); quality subsets +0.0219 to +0.0236. **Spatial null: p = 0.14** (342 footprints).

**Frozen rule.** I reach **Row 4 (lower visual only), not killed** (upper limit +0.0264 clears 0.010, which excludes only effects ≥ roughly half of C2's size). Row 4 vs. Row 1 was razor-thin: cuneus averaged +0.00984 vs. 0.01000 (<0.1 standard error; resampling splits 53%/47%), yet the failed spatial null still overrides Row 1 to **revise**.

**Strongest case against biology.** Outliers do *not* drive W4 (median +0.0256; 10% trimmed mean +0.0233; without top five people +0.0216). The real threat is **spatially structured between-run artifact**:
- *Non-visual artifacts dwarf visual cortex.* Leave-one-region-out checks put four non-visual parcels *above* every visual parcel: medial orbitofrontal (+0.099, >4× visual cortex), entorhinal (+0.048), paracentral (+0.034, at the brain's top far from sinuses), and inferior temporal (+0.030).
- *Uncorrected eddy currents and a 40% gradient jump.* **Eddy currents** (stray currents from gradient switching) distort images differently across gradient strengths. WAND lacked eddy-current and outlier correction, yet Run 1 (18 ms) used ~283 mT/m vs. ~203 mT/m in Run 2 (30 ms). Static b-value error cancels in a still head, but W4's exploratory math shows a 1% *between-run* visual b-value error adds +0.014—over half the effect.
- *Opposite scan order does not clear amplitude errors.* Short-before-long (WAND) vs. long-before-short (C2) argues against monotonic heating drift, **not** amplitude-dependent eddy currents, concomitant fields, or vibration: shorter diffusion times always require stronger gradients across C1, C2, and W4.
- *Anatomy and floor sensitivity.* Gyral labels mix visual areas; centre distance cuts excess 19% (halving cuneus to +0.0055 exploratorily); removing noise-floor correction cuts it 23%.

**Takeaway.** W4 rules out a seven-person fluke and monotonic drift, *not* location/amplitude bias or non-biological causes. **What changes my mind:** full eddy-current, outlier, and local b-value correction on WAND showing true upper/lower visual areas clearing a clean spatial null.

### 3.2 P1: head position without learning

**Integrity.** All 14 locked hashes match the freeze; your approval logs the matching plan hash before Stage B ran once. Partial exposure to C1 (shared rescan errors without position or MD) was disclosed. Post-hoc checks stay separate.

**Preregistered results (recomputed independently, 7 rescans).** Every estimate, standard error, degrees of freedom, and interval reproduced exactly:
- **Primary slope (19 ms):** **+0.732** (−0.260 to +1.724; standard error 0.290; 2.67 effective degrees of freedom). Six of seven people were positive, including all five movers (median +0.61); the lone negative slope held ~1% weight.
- **Leave-one-out, tissue, and robustness:** Every leave-one-out slope stayed ≥ +0.50 (clearing 0.36); cortex (+0.74) and white matter (+0.71) matched closely (difference −0.05, −0.32 to +0.22); ventricles were uninformative (+0.87, −1.40 to +3.13). All seven robustness checks gave +0.70 to +0.78, every interval crossing zero.
- **Physical checks:** *Near isocentre* **failed**: MD rose **+1.75%** (+0.13% to +3.36%, vs. ±0.25% expected) in six of seven people. *49 ms alone* was cleanly positive (**+1.06**, +0.43 to +1.69; 49 minus 19 ms undecided at +0.33). *Direction* gave positive slopes in upward (+0.64) and downward (+0.80) movers, but raw superior-cortex MD reversed sign in only 2 of 5 movers because the session-2 rise swamped upward shifts.

**Exploratory findings (separate).** Post-hoc checks found flat 1–3% shifts of diffusion shells relative to zero-b-value images—a gain offset, not a b-value error. Dropping one person with an extreme 19 ms outlier (whose 49 ms slope disagreed sharply) cuts the standard error nearly fivefold (0.290 to 0.062) to +0.50 (+0.25 to +0.75). Refitting MD *without* zero-b-value images cancels common offsets, giving +0.88 (+0.11 to +1.65) at 19 ms and +1.00 (+0.37 to +1.64) at 49 ms while cutting near-isocentre drift to +0.6% and +0.4%—yet dropping the largest mover still sends 19 ms across zero (+0.66, −0.22 to +1.54).

**Frozen rule.** I reach **Outcome 3 (Inconclusive)**, missing "Supported" only on lower bound > 0 (p = 0.096 at 2.67 degrees of freedom). The rule worked well: seven people with a failed isocentre check cannot confirm a confound.

**Strongest case against a position confound.** The primary test and two of four physical checks failed; the no-b0 fit was chosen post-hoc on the same seven people without independent verification; Stage A noted an unexplained 11% distortion-strength mismatch and scan order is unreleased; and in L1, a motor-over-control drop (−1.1%) and position-independent hippocampal rebound (+2.7%) survived linear adjustment.

**Takeaway.** P1 shows seven rescans cannot settle the slope and exposes a 1–3% same-day MD baseline hazard near isocentre; it neither confirms nor clears L1. **What changes my mind:** a pre-registered no-learning test across many repositioning pairs (a larger multi-session Connectom cohort or moved phantom) using an offset-tolerant MD fit.

---

## 4. Where I disagree with the reports

1. **W4's spatial null is muddied both ways.** Keeping seven air-sinus regions in the null inflates it with obvious distortion (medial orbitofrontal +0.099), yet paracentral (+0.034), far from sinuses, *also* beats every visual parcel. W4 also omits that observed between-person spread (standard deviation 0.019) nearly tripled its simulation (0.007).
2. **W4 over-credits opposite scan order.** Reversing order rules out monotonic heating drift, *not* gradient-amplitude eddy currents or concomitant fields, which act identically across C1, C2, and W4.
3. **W4's top next step (Cardiff's proprietary coil map) is the wrong bottleneck.** Vendor coil files are often restricted by non-disclosure agreements, whereas WAND's missing eddy-current correction can run locally now.
4. **P1 treats its post-hoc no-b0 fit too warmly and downplays its Gate 2 miss.** Gate 2 projected a 0.044 standard error (0.125 stress) from within-scan noise despite C1 having already shown large rescan errors in these same seven people. Because the exploratory 19 ms fit still crosses zero without the largest mover, its real lesson is the 1–3% offset hazard, not confirmation.

---

## 5. Tests together and primary literature check

- **P1 → C1 and W4:** P1 confirmed steep uncorrected b-value drop-off on 300 mT/m Connectom scanners (−10% at 60 mm, −18% at 80 mm, −22% at 90 mm) and 1–3% offsets flipping sign between 19 and 49 ms—explaining C1's noisy rescans and underscoring that high-gradient artifacts easily rival W4's 2–3% visual signal.
- **W4 → C2:** W4 rules out seven-person overfitting and monotonic drift in C2, while sharpening C2's weak upper-visual response and unresolved amplitude/location bias.
- **P1 → L1:** Stage A showed L1's MD changes match the Connectom coil's quadratic height curve—including sign reversal below isocentre (slope 0.72, 0.61 to 0.83)—and Stage B showed 1–3% near-isocentre shifts without learning, leaving L1 unsafe to cite as plasticity though not disproven.

**Primary papers verified locally:** *Chan et al. (2025)* and *Uhl et al. (2024, 2026)* already report longer apparent exchange times in visual, motor, and somatosensory cortex, and Uhl et al. (2024) noted incomplete myelin alignment ("visual cortex is slow" is not novel). *Huang et al. (2022)* confirms CDMD's interspersed zero-b-value sampling, geometric warping, and nominal (uncorrected) b-values.  
**Not available locally (no downloads allowed):** *Griffa et al. (2026)*, *Brodt et al. (2020)*, the *WAND* protocol paper and correction/Table S3, *Koller et al. (2021)* (Microstructural Image Compilation with Repeated Acquisitions, MICRA), and *Aggarwal et al. (2020)*. Claims relying on them stay provisional.

---

## 6. Settled vs. open (with confidence)

- **Settled (Class 2, high confidence):** W4 repeated the +0.023 average across 133 people with opposite scan order, failed spatial specificity (p = 0.14), and holds non-visual spatial errors (+0.03 to +0.10) above visual cortex. CDMD's seven rescans cannot settle the slope and show 1–3% near-isocentre MD shifts. Neither line justifies drafting or scanning today.
- **Still open:** Whether W4's excess survives eddy-current, outlier, and local b-value correction (*low confidence* in biology today). Whether no-learning repositioning reproduces L1's slope in a larger cohort (*medium confidence* in a confound, given L1's height reversal and P1's 49 ms slope, tempered by P1's failed primary test).

---

## 7. Recommendations and the case for stopping

- **Verdicts:** Visual cortex **REVISE** (one strict local gate, then advance or kill). Head position / learning **REVISE / PAUSE** (never re-mine CDMD's seven rescans).
- **Lead paper & honest claims today:** Neither paper is ready to draft; visual cortex leads if it survives cleanup. *Visual claim:* across three high-gradient datasets (154 people), visual cortex loses less diffusion-time signal than starting signal or group myelin predicts, but the effect is uneven across visual banks and not separated from location/amplitude artifacts. *Head-position claim:* L1's MD changes match Connectom gradient nonlinearity across heights, but seven no-learning rescans were inconclusive and showed 1–3% baseline offsets.
- **Single most valuable next step:** **Locally reprocess WAND's existing 18 and 30 ms scans with full eddy-current and outlier correction, then run one frozen diagnostic** on visual excess, true upper/lower visual areas, and a clean spatial null auditing sinus regions separately. *Cost:* low (1–2 days local compute; zero scanning/permissions). *Risk:* WAND is exposed, so passing stays Class 2 and cannot exclude amplitude-dependent b-value error without a coil map or matched-gradient scan. *Stop result:* **kill the visual line** if excess drops < +0.010, upper visual stays < +0.010, or a clean spatial null fails (p ≥ 0.05).
- **Scanning hold:** **Keep the hold.** Desk enquiries only (Cardiff coil map, local gradient limits, specimens).
- **Case for stopping now:** Stopping both lines today is defensible: visual cortex's slow decay is published, the ~2.3% non-myelin excess sits in an artifact-heavy regime, and publication still demands an expensive 9.4 T or matched-gradient study; meanwhile, head position critiques one study and leaves a residual. Proceed only if you will enforce the stop rule.

---

## 8. Decisions needed from you

1. **WAND eddy-current diagnostic (visual gate).** Authorize local eddy-current/outlier reprocessing on existing WAND 18/30 ms scans, returning a frozen plan with a hard kill rule before opening outcomes? *Default:* **Approve.** *Change if:* ~2.3% excess does not justify 1–2 days of compute (**kill now**). *Undecided:* paused.
2. **Head-position follow-up.** Authorize a metadata-only check on public MICRA repeat scans (six people, five sessions) plus a brief factual email to Griffa et al. asking whether voxelwise b-value correction was applied? *Default:* **Approve both** (frozen offset-tolerant plan before MICRA reads; email reviewed before sending). *Change if:* **pause** until Decision 1 reports, or **MICRA metadata only**. *Undecided:* paused; L1 is not cited as biology.
3. **Portfolio priority and scanning hold.** Keep visual cortex as prospective lead (no drafting), keep scanning on hold, allow desk enquiries only (including Cardiff coil-map availability). *Default:* **Approve.** *Change if:* Decision 1 kills visual cortex (head position leads). *Undecided:* hold remains.
4. **Decision-record update.** Draft a proposed Class 2 update logging W4 and P1 outcomes for your sign-off? *Default:* **Approve.** *Change if:* defer until Decision 1 reports. *Undecided:* untouched.

```text
[ ] 1  WAND eddy-current diagnostic (hard kill rule):  approve / kill visual line now / pause
[ ] 2  Head-position next step:                        MICRA metadata + author query / MICRA metadata only / pause / kill
[ ] 3  Visual lead (no drafting) & keep scanning hold: approve / revise
[ ] 4  Draft decision-record update for sign-off:      approve / defer
```

*If defaults are approved,* agents return a frozen WAND plan, MICRA metadata check, draft author email, and decision-record diff before opening outcomes or contacting anyone. *Forbidden without approval:* re-analysing CDMD's seven rescans, unapproved image reads or author contact, scanning, claim promotion, or editing the decision record.

---

## 9. Sources and receipts

Paths are relative to this folder. Headline values and intervals were independently recomputed from saved tables and block arrays via a temporary script outside the repository (no MRI volumes opened; no new models fitted).

| Topic | Sources |
|---|---|
| Rulings & prior briefing | [`../research_decision_record.md`](../research_decision_record.md), [`2026-12-23_PI_BRIEFING_FINAL.md`](2026-12-23_PI_BRIEFING_FINAL.md) |
| W4 plan, lock, approval, report & checks | [`ANALYSIS_PLAN.md`](../analysis/2026-12-23_W4_wand_two_time/ANALYSIS_PLAN.md), [`PLAN_LOCK.json`](../analysis/2026-12-23_W4_wand_two_time/PLAN_LOCK.json), [`APPROVAL.txt`](../analysis/2026-12-23_W4_wand_two_time/APPROVAL.txt), [`REPORT.md`](../analysis/2026-12-23_W4_wand_two_time/REPORT.md), [`stageB_output.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/stageB_output.txt), [`exploratory.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/exploratory.txt), [`limits.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/limits.txt), [`simulation.txt`](../analysis/2026-12-23_W4_wand_two_time/verification/simulation.txt) |
| W4 saved tables (recomputation) | [`results_real.json`](../data/external/wand_w4_private/results_real.json), [`person_real.csv`](../data/external/wand_w4_private/person_real.csv), [`axcaliber_long.parquet`](../data/external/wand_w0_private/release/axcaliber_long.parquet), [`predictors_wide_gm70.csv`](../data/external/wand_w0_private/release/predictors_wide_gm70.csv), [`participants.csv`](../data/external/wand_w0_private/release/participants.csv), [`parcels_DKT.csv`](../analysis/2026-12-22_C3_cortical_biology/derived/parcels_DKT.csv) |
| P1 plan, freeze, approval, gates, report & results | [`ANALYSIS_PLAN.md`](../analysis/2026-12-23_P1_cdmd_head_position/ANALYSIS_PLAN.md), [`FREEZE.json`](../analysis/2026-12-23_P1_cdmd_head_position/FREEZE.json), [`APPROVED.txt`](../analysis/2026-12-23_P1_cdmd_head_position/APPROVED.txt), [`GATES.md`](../analysis/2026-12-23_P1_cdmd_head_position/GATES.md), [`REPORT.md`](../analysis/2026-12-23_P1_cdmd_head_position/REPORT.md), [`stageB_primary.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/stageB_primary.json), [`expected_effect.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/expected_effect.json), [`exploratory.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/exploratory.json), [`exploratory_nob0.json`](../analysis/2026-12-23_P1_cdmd_head_position/results/exploratory_nob0.json), [`verify_stageB.json`](../analysis/2026-12-23_P1_cdmd_head_position/verification/verify_stageB.json) |
| Earlier campaign reports | [`C1 REPORT.md`](../analysis/2026-12-22_C1_cdmd_cortical_timing/REPORT.md), [`C2 REPORT.md`](../analysis/2026-12-22_C2_connectome_cortical_timing/REPORT.md), [`L1 REPORT.md`](../analysis/2026-12-22_L1_motor_learning/REPORT.md), [`W0 HANDOFF.md`](../analysis/2026-12-22_W0_wand_preparation/HANDOFF.md) |
| Verified primary papers | [`chan_2025_nexi_500mtm_c2.txt`](../docs/papers/extracted/chan_2025_nexi_500mtm_c2.txt), [`uhl_2024_nexi_300mtm.txt`](../docs/papers/extracted/uhl_2024_nexi_300mtm.txt), [`uhl_2026_reduced_nexi_c2.txt`](../docs/papers/extracted/uhl_2026_reduced_nexi_c2.txt), [`huang_2022_cdmd_dataset.txt`](../docs/papers/extracted/huang_2022_cdmd_dataset.txt) |
