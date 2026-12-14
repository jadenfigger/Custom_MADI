<#
.SYNOPSIS
    Hide or restore routing context (AGENTS.md, CLAUDE.md, Claude auto-memory) around a Stage 1 blind audit.

.DESCRIPTION
    Renames each item to "<name>.stage1hidden" (-Hide) or back (-Restore). Idempotent: an item already in
    the requested state is skipped, and nothing is ever overwritten. Works from any current directory.
    See docs/agent_workflows/milestone_reconciliation.md.

.EXAMPLE
    .\docs\agent_workflows\blind_audit_toggle.ps1 -Hide
    .\docs\agent_workflows\blind_audit_toggle.ps1 -Status
    .\docs\agent_workflows\blind_audit_toggle.ps1 -Restore
#>
[CmdletBinding(DefaultParameterSetName = 'Status')]
param(
    [Parameter(ParameterSetName = 'Hide', Mandatory = $true)][switch]$Hide,
    [Parameter(ParameterSetName = 'Restore', Mandatory = $true)][switch]$Restore,
    [Parameter(ParameterSetName = 'Status')][switch]$Status
)

$ErrorActionPreference = 'Stop'
$Suffix = '.stage1hidden'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$MemoryDir = Join-Path $env:USERPROFILE '.claude\projects\C--Miscellaneous-Coding-Projects-Python-mri-processing-processing-madi-gpu-Custom-MADI\memory'

$Items = @(
    @{ Label = 'AGENTS.md';   Path = Join-Path $RepoRoot 'AGENTS.md' },
    @{ Label = 'CLAUDE.md';   Path = Join-Path $RepoRoot 'CLAUDE.md' },
    @{ Label = 'auto-memory'; Path = $MemoryDir }
)

function Get-ItemState([string]$Path) {
    $live = Test-Path -LiteralPath $Path
    $hidden = Test-Path -LiteralPath ($Path + $Suffix)
    if ($live -and $hidden) { return 'CONFLICT' }
    if ($live) { return 'visible' }
    if ($hidden) { return 'hidden' }
    return 'absent'
}

function Move-Safely([string]$From, [string]$To, [string]$Label) {
    if (Test-Path -LiteralPath $To) {
        Write-Warning "$Label : target '$To' already exists; left both untouched."
        return
    }
    Rename-Item -LiteralPath $From -NewName (Split-Path -Leaf $To)
    Write-Host "$Label : renamed -> $(Split-Path -Leaf $To)"
}

foreach ($item in $Items) {
    $path = $item.Path
    $label = $item.Label
    $state = Get-ItemState $path
    switch ($PSCmdlet.ParameterSetName) {
        'Hide' {
            switch ($state) {
                'visible'  { Move-Safely $path ($path + $Suffix) $label }
                'hidden'   { Write-Host "$label : already hidden" }
                'absent'   { Write-Host "$label : not present, skipped" }
                'CONFLICT' { Write-Warning "$label : both live and $Suffix copies exist; resolve by hand." }
            }
        }
        'Restore' {
            switch ($state) {
                'hidden'   { Move-Safely ($path + $Suffix) $path $label }
                'visible'  { Write-Host "$label : already visible" }
                'absent'   { Write-Host "$label : not present, skipped" }
                'CONFLICT' { Write-Warning "$label : both live and $Suffix copies exist; resolve by hand." }
            }
        }
        default { Write-Host ("{0,-12} {1}" -f $label, $state) }
    }
}

if ($PSCmdlet.ParameterSetName -eq 'Restore') {
    Write-Host "`ngit status --short (AGENTS.md / CLAUDE.md must not show as deleted):"
    git -C $RepoRoot status --short
}
