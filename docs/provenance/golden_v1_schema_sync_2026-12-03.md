# Golden Fixture `cpu_gpu_golden_v1.npz` Schema Sync (2026-12-03)

## Context
`GeometryStats` in `madi/ensemble.py` gained two spatial-uncertainty metadata fields (`realised_vi_spatial_se` and `validation_blocks_per_axis`) after `tests/physics_audit/data/cpu_gpu_golden_v1.npz` was originally generated, causing `tests/physics_audit/test_gpu_golden.py` to fail with `KeyError: 'realised_vi_spatial_se'`.

## Bitwise Verification Prior to Sync
Replaying `madi.walker_gpu.run_walk_Y(..., classifier="exact", use_gpu=False)` on the original `seeds`, `annulus`, `kd_*`, `initial_positions`, `increments`, and `acceptance_uniforms` arrays inside `cpu_gpu_golden_v1.npz` reproduced:
- `Y_cpu`: bit-for-bit identical (`np.array_equal == True`)
- `escaped_cpu`: exact match (`0 == 0`)
- `occupancy_fraction_cpu`: bit-for-bit identical (`np.array_equal == True`)

Hardware CUDA replay (`use_gpu=True`, NVIDIA GeForce RTX 2060) matched CPU reference to `max |dY| = 5.68e-14`, `escaped == 0`, `max |docc| = 0.0`.

## Schema Sync Applied
All numerical arrays (`seeds`, `annulus`, `kd_*`, `initial_positions`, `increments`, `acceptance_uniforms`, `Y_cpu`, `escaped_cpu`, `occupancy_fraction_cpu`, `schema`, `config_json`) were preserved unchanged; only the two missing `GeometryStats` keys (`realised_vi_spatial_se: NaN`, `validation_blocks_per_axis: 0`) were added to `case_json["geometry"]` and the companion `.sha256` file was updated:
- Previous SHA-256: `9db549929e5b63542b5de335fbc415419d3e61909f82dc0604aa98fb366ec9df`
- Updated SHA-256: `cf19269d60ad40c34bc22f7ebfe9500fa8f31fa61d686f4ac9136dd73becb3bd`
