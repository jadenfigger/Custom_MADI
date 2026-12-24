"""Hash the plan and every script that touches outcomes. Refuses to overwrite, and refuses if outcome values already exist."""
import hashlib
from datetime import datetime
from common import *
f = STUDY/'PLAN_FREEZE.json'; assert not f.exists() and not (OUT/'regional.csv').exists()
L = ['ANALYSIS_PLAN.md', *[f'scripts/{n}.py' for n in ('common', 's01_register', 's01b_zshift', 's01c_fallback', 's02_correspondence', 's03_extract', 's04_analysis', 's05_run')]]
f.write_text(json.dumps(dict(frozen=datetime.now().astimezone().isoformat(), note='No regional CMRO2/OEF value or visual-minus-rest value had been computed.', w0_release_status_sha256=hashlib.sha256((R0/'release_status.json').read_bytes()).hexdigest(), share_receipts_sha256=hashlib.sha256((W3/'share_receipts.json').read_bytes()).hexdigest(), sha256={k: hashlib.sha256((STUDY/k).read_bytes()).hexdigest() for k in L}), indent=1)); print(f.read_text())
