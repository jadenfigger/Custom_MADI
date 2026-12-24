"""Select/merge declared C1 and C2 columns into adapter-ready tables. No transformation of T beyond the adapter's sign."""
import json, pandas as pd; from pathlib import Path
S = Path(__file__).resolve().parents[1]; R = S.parents[1]; B = S / "stageB"
c1 = pd.read_csv(R / "analysis/2026-12-22_C1_cdmd_cortical_timing/tables/parcel_session_T.csv")
c1 = c1[(c1.part == "real") & c1.eligible]
c2 = pd.read_csv(R / "analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_timing_long.csv").query("subject < 8")
sg = pd.read_csv(R / "analysis/2026-12-22_C2_connectome_cortical_timing/outputs/parcel_signal_long.csv").query("subject < 8")
K = ["subject", "session", "hemisphere", "parcel"]
an = sg[(sg.delta_ms == 27) & (sg.b == 1000)][K + ["anisotropy_power_l2"]].rename(columns={"anisotropy_power_l2": "aniso_l2"})
for b in (2500, 5000):
    a = c1[c1.b_s_mm2 == b]; a.to_csv(B / f"input_C1_b{b}.csv", index=False)
    e = sg[(sg.delta_ms == 27) & (sg.b == b)][K + ["lnE_median"]]
    d = c2.merge(an, on=K, validate="1:1").merge(e, on=K, validate="1:1"); assert len(d) == len(c2); d.to_csv(B / f"input_C2_b{b}.csv", index=False)
    rel = lambda n: (B / n).relative_to(R).as_posix()
    def ad(tc): return {
      "C1": dict(csv=rel(f"input_C1_b{b}.csv"), parc="DK", participant="participant", hemi="hemi", region="parcel", timing="T", sign=-1, conv=["ADC19_um2_ms"],
                 source_quote="T = ln S(49 ms) - ln S(19 ms) at matched b, S normalized to b0"),
      "C2": dict(csv=rel(f"input_C2_b{b}.csv"), parc="DKT", participant="subject", hemi="hemisphere", region="parcel", timing=tc, sign=-1, conv=["adc_b1000_um2_per_ms", "aniso_l2"],
                 source_quote="Primary metric. Median over voxels of ln[S(b,45)/S0(45)] - ln[S(b,27)/S0(27)]. T < 0 means more attenuation at 45 ms")}
    json.dump(ad(f"T_b{b}"), open(B / ("adapter.json" if b == 2500 else "adapter_b5000.json"), "w"), indent=1)
    json.dump(ad(f"T_sh_b{b}"), open(B / f"adapter_sh_b{b}.json", "w"), indent=1)
    print(b, "C1 parcels/participants", a.groupby(["hemi", "parcel"]).ngroups, a.participant.nunique(), "| C2", d.groupby(["hemisphere", "parcel"]).ngroups, d.subject.nunique())
print("C1 ineligible:", sorted(set(map(tuple, pd.read_csv(R / "analysis/2026-12-22_C1_cdmd_cortical_timing/tables/parcel_definition.csv").query("not eligible")[["hemi", "dk_label" if 0 else "parcel"]].values))) if 0 else "")
