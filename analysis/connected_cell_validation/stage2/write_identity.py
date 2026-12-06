"""Write manifest/stage1_identity.json: the hashes Stage 2 must find in the returned outputs (lead-owned)."""
import hashlib, json, sys
from pathlib import Path
STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY / "stage2"))
from ccv.runner import code_sha256  # noqa: E402
import fitlib  # noqa: E402


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


arch = STUDY / "sol/transfer/ccv_transfer_ccv-v1-production.tar.gz"
ident = {
    "written": "2026-12-06",
    "code_sha256": code_sha256(),
    "design_sha256": h(STUDY / "DESIGN.md"),
    "interfaces_sha256": h(STUDY / "INTERFACES.md"),
    "manifests": {p.name: h(p) for p in sorted((STUDY / "manifest").glob("manifest_*.json"))},
    "transfer_archive": {"file": arch.relative_to(STUDY).as_posix(), "sha256": h(arch) if arch.exists() else None},
    "banks": {k: {"path": str(v.relative_to(fitlib.REPO)), "sha256": fitlib.sha256_file(v)} for k, v in fitlib.BANK_PATHS.items()},
    "universal_bank": {"path": str(fitlib.UNIVERSAL_PATH.relative_to(fitlib.REPO)), "bytes": fitlib.UNIVERSAL_PATH.stat().st_size},
}
out = STUDY / "STAGE1_IDENTITY.json"   # outside the archive globs, so no circular hash
out.write_text(json.dumps(ident, indent=1) + "\n")
print(json.dumps(ident, indent=1))
