"""Encoding set for the real Connectome 2.0 shells (ds006181 / ds007739): delta 6 ms, Delta 13 and 30 ms.

The Stage-1 set paired Connectome-2.0 timing with the wrong b grid (Delta 13 only to b 2400 at a 300 mT/m limit,
Delta 30 on the CDMD Delta-19 grid). The real data are Delta 13: b 1500, 2400, 3450, 4750, 6000 and Delta 30:
b 2300, 4250, 6750, 9850 (plus b >= 13500 shells this model is not meant for), acquired at up to 500 mT/m.
Writes analysis/neuropil_waveform_pilot/sim/encodings_c2real/encodings.{npz,json}; column 0 is b = 0.

  python -m analysis.neuropil_waveform_pilot.realdata.build_c2_encodings
"""
import json
import math

import numpy as np

from analysis.neuropil_waveform_pilot.sim import waveforms as W

G_C2 = 0.500  # T/m, Connectome 2.0 gradient limit
SHELLS = {13.0: (1500, 2400, 3450, 4750, 6000), 30.0: (2300, 4250, 6750, 9850)}
OUT = W.HERE / "encodings_c2real"


def build():
    bld = W._Builder()
    first = W._unit_norm(W.pair_shape(6.0, 13.0))
    s0 = bld.shape_index(first)
    bld.add(dict(family="B0", label="b0", b_nominal=0.0, G_peak_mT=0.0, slew_T_per_m_s=0.0, shape_type="NONE",
                 delta=None, Delta=None, TE_min=None), [[(s0, 0.0, W.EX)]])
    for Delta, bl in SHELLS.items():
        shape = W.pair_shape(6.0, Delta)
        bu = W.b_of_unit_shape(shape)
        for b in bl:
            G = math.sqrt(b / bu)
            assert G <= G_C2, (Delta, b, G)
            meta = W._pgse_meta(6.0, Delta, b, G, shape, None)
            meta.update(family="PGSE_C2real", scanner="C2", label=f"C2real_d6_D{Delta:g}_b{b}")
            bld.add(meta, [[(bld.shape_index(W._unit_norm(shape)), G, W.EX)]])
    C = len(bld.cols)
    ngr = np.zeros(C, int)
    ts = -np.ones((C, 2, 3), int)
    tG = np.zeros((C, 2, 3))
    tn = np.zeros((C, 2, 3, 3))
    columns = []
    for c, (meta, groups) in enumerate(bld.cols):
        ngr[c] = len(groups)
        for g, terms in enumerate(groups):
            for t, (s, G, n) in enumerate(terms):
                ts[c, g, t], tG[c, g, t], tn[c, g, t] = s, G, n
        meta = dict(meta, col=c, ngroups=len(groups))
        columns.append(meta)
    info = dict(note="real Connectome 2.0 shells, G limit 500 mT/m", GAMMA=W.GAMMA, H_MS=W.H_MS,
                N_STRIDES=W.N_STRIDES, T_MAX_MS=W.T_MAX_MS, sim_clock_start_ms=W.START_MS)
    enc = W.EncodingSet(np.array(bld.shapes), ngr, ts, tG, tn, columns, [], info)
    for c in range(C):
        Bt = W.btensor_of_column(enc, c).sum(axis=0)
        columns[c]["b_total"] = float(np.trace(Bt))
        columns[c]["B_eig"] = [float(x) for x in np.sort(np.linalg.eigvalsh(Bt))[::-1]]
        wf = W.reconstruct_waveform(enc, c)
        nz = np.nonzero(np.abs(wf).sum(axis=(0, 2)))[0]
        columns[c]["total_ms"] = float((nz[-1] + 1) * W.H_MS) if len(nz) else 0.0
    return enc


def main():
    enc = build()
    OUT.mkdir(parents=True, exist_ok=True)
    enc.to_npz(OUT / "encodings.npz")
    (OUT / "encodings.json").write_text(json.dumps(W._jsonable({"n_shapes": int(enc.shapes.shape[0]),
                                                                  "n_columns": enc.n_cols, "columns": enc.columns,
                                                                  "infeasible": [], "info": enc.info}), indent=1))
    for c in enc.columns:
        print(f"{c['col']:2d} {c['label']:22s} b_total {c['b_total']:7.0f}  G {c['G_peak_mT']:6.1f} mT/m  "
              f"ends {c['total_ms']:.1f} ms")


if __name__ == "__main__":
    main()
