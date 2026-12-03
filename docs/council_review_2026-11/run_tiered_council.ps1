$ErrorActionPreference = "Continue"

$CLAUDE_BIN = "C:\Users\jaden\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\claude-code\2.1.325\806e0a45e6f5\claude.exe"

$T1_PROMPT = Get-Content -Raw ".council\tier1_prompt.md"
$T2_BASE   = Get-Content -Raw ".council\tier2_prompt.md"
$T3_BASE   = Get-Content -Raw ".council\tier3_prompt.md"

$T2_PROMPT = $T2_BASE + "`n`nIMPORTANT UPDATE: There are now 12 independent worker reports in .council\tier1_workers\ (files 04 through 15: six from GPT-6.1 Terra and six from Claude Haiku 5.5). Read and synthesize ALL 12 reports."

$T3_PROMPT = $T3_BASE + "`n`nIMPORTANT UPDATE: Read BOTH updated Tier 2 frontier syntheses at .council\tier2_frontier\opus_5_5_synthesis_v2.md (Claude Opus 5.5) and .council\tier2_frontier\astra_6_0_synthesis_v2.md (GPT-6 Astra), AND also read your previous Tier 3 master report at .council\FINAL_MASTER_REPORT.md (as well as the 12 worker files 04 through 15 in .council\tier1_workers\ for primary verification). Compare how the full 12-agent cross-family swarm (6 Terra + 6 Haiku) and Opus 5.5's synthesis shift, deepen, or overturn your previous Tier 3 conclusions, and integrate the strongest insights across both iterations into a comprehensive v2 master report."

Write-Host "=== TIER 1: Launching 6 Claude Haiku 5.5 workers (10-15) alongside existing 6 Terra reports (04-09) ===" -ForegroundColor Cyan

$t1Jobs = @(
    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 10: Biophysical theory, mathematical assumptions, and alignment with Novikov's coarse-graining and time-dependent diffusion framework."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\10_haiku_novikov_theory.md"
    }

    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 11: Transcytolemmal water exchange, shutter-speed effects, and Charles Springer's physiological/metabolic modeling perspective."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\11_haiku_springer_exchange.md"
    }

    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 12: Multi-compartment parameter degeneracy, flat optimization landscapes, and Ileana Jelescu's validation standards."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\12_haiku_jelescu_degeneracy.md"
    }

    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 13: Unconventional opportunities - where this work could carve out a surprising or underexplored niche in diffusion MRI."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\13_haiku_novelty.md"
    }

    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 14: Rhetorical and structural critique of madi_post_abstract_v3.html - claims that outrun the data or need stronger framing."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\14_haiku_narrative_audit.md"
    }

    Start-Job -ArgumentList $PWD.Path, $T1_PROMPT, $CLAUDE_BIN -ScriptBlock {
        param($dir, $prompt, $claudeExe)
        Set-Location $dir
        $full = "$prompt`n`nFocus Lens 15: Pathology and translational potential - tumor microenvironment, edema, neuroinflammation, or white/gray matter applications."
        $full | & $claudeExe -p --model haiku --allowedTools "Read,Glob,Grep" 2>$null |
            Out-File -Encoding utf8 ".council\tier1_workers\15_haiku_translational.md"
    }
)

$t1Jobs | Wait-Job | Out-Null
$t1Jobs | Remove-Job
Write-Host "Tier 1 complete (6 Haiku reports added; all 12 reports 04-15 ready)." -ForegroundColor Green

Write-Host "=== TIER 2: Launching Claude Opus 5.5 to synthesize all 12 reports ===" -ForegroundColor Cyan

$T2_PROMPT | & $CLAUDE_BIN -p --model opus --allowedTools "Read,Glob,Grep" 2>$null |
    Out-File -Encoding utf8 ".council\tier2_frontier\opus_5_5_synthesis_v2.md"

Write-Host "Tier 2 complete (opus_5_5_synthesis_v2.md generated)." -ForegroundColor Green

Write-Host "=== TIER 3: Launching GPT-6 Astra to synthesize Opus v2 + Astra v2 + previous Tier 3 report ===" -ForegroundColor Cyan

$T3_PROMPT | codex exec -m gpt-6-astra -s read-only - 2>$null |
    Out-File -Encoding utf8 ".council\FINAL_MASTER_REPORT_v2.md"

Write-Host "Done! Final cross-model master report saved to .council\FINAL_MASTER_REPORT_v2.md" -ForegroundColor Green
