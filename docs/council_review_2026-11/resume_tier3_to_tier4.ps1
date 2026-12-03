$ErrorActionPreference = "Continue"

$CLAUDE_BIN = "C:\Users\jaden\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\claude-code\2.1.325\806e0a45e6f5\claude.exe"

# Ensure the Tier 4 prompt files exist before starting
if (-not (Test-Path ".council\tier4_astra_prompt.md") -or -not (Test-Path ".council\tier4_opus_edit_prompt.md")) {
    Write-Error "Missing Tier 4 prompt files in .council\. Run Step 2 first to generate them."
    exit 1
}

$T3_BASE  = Get-Content -Raw ".council\tier3_prompt.md"
$T4_ASTRA = Get-Content -Raw ".council\tier4_astra_prompt.md"
$T4_OPUS  = Get-Content -Raw ".council\tier4_opus_edit_prompt.md"

$T3_PROMPT = $T3_BASE + "`n`nIMPORTANT UPDATE: Read BOTH updated Tier 2 frontier syntheses at .council\tier2_frontier\opus_5_5_synthesis_v2.md (Claude Opus 5.5) and .council\tier2_frontier\astra_6_0_synthesis_v2.md (GPT-6 Astra), AND also read your previous Tier 3 master report at .council\FINAL_MASTER_REPORT.md if present (as well as the 12 worker files 04 through 15 in .council\tier1_workers\ for primary verification). Compare how the full 12-agent cross-family swarm (6 Terra + 6 Haiku) and Opus 5.5's synthesis shift, deepen, or overturn prior conclusions, and integrate the strongest insights into a comprehensive v2 master report."

$T3_OUT = ".council\FINAL_MASTER_REPORT_v2.md"
$T4_OUT = ".council\HUMAN_READABLE_SYNTHESIS.md"

Write-Host "=== TIER 3: Launching GPT-6 Astra for Dialectical Meta-Synthesis ===" -ForegroundColor Cyan

$T3_PROMPT | codex exec -m gpt-6-astra -s read-only - 2>$null |
    Out-File -Encoding utf8 $T3_OUT

if ((Get-Item $T3_OUT).Length -lt 50) {
    Write-Error "Tier 3 output looks empty - check if OpenAI usage has reset or run codex without 2>`$null to inspect."
    exit 1
}
Write-Host "Tier 3 complete -> $T3_OUT" -ForegroundColor Green

Write-Host "=== TIER 4A: GPT-6 Astra drafting human-readable synthesis with [Root: ...] provenance ===" -ForegroundColor Cyan

$T4_ASTRA | codex exec -m gpt-6-astra -s read-only - 2>$null |
    Out-File -Encoding utf8 $T4_OUT

if ((Get-Item $T4_OUT).Length -lt 50) {
    Write-Error "Tier 4A output looks empty - check OpenAI usage limits."
    exit 1
}
Write-Host "Tier 4A complete -> Initial draft written to $T4_OUT" -ForegroundColor Green

Write-Host "=== TIER 4B: Claude Opus 5.5 co-authoring and auditing $T4_OUT in place ===" -ForegroundColor Cyan

$T4_OPUS | & $CLAUDE_BIN -p --model opus --allowedTools "Read,Edit,Glob,Grep"

Write-Host "=== ALL DONE! Final co-authored report saved to $T4_OUT ===" -ForegroundColor Green
