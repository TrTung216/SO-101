param([switch]$Headless, [switch]$Demo1, [switch]$PickPlace, [ValidateRange(0, 2147483647)][int]$Steps = 0)
$ErrorActionPreference = 'Stop'
$env:VIRTUAL_ENV = Join-Path $PSScriptRoot '.venv'
$env:PATH = "$env:VIRTUAL_ENV\Scripts;$env:PATH"
Set-Location (Join-Path $PSScriptRoot 'IsaacLab')
$scriptPath = Join-Path $PSScriptRoot 'scripts\run_simulation.py'
$sceneArgs = @("--steps", "$Steps")
if ($Demo1) { $sceneArgs += "--demo1" }
if ($PickPlace) { $sceneArgs += "--pick_place" }
if ($Headless) {
    & "$env:VIRTUAL_ENV\Scripts\python.exe" $scriptPath --headless @sceneArgs
} else {
    & "$env:VIRTUAL_ENV\Scripts\python.exe" $scriptPath @sceneArgs
}
$simulationExitCode = $LASTEXITCODE
if ($PickPlace -and $simulationExitCode -eq 0) {
    $resultPath = Join-Path $PSScriptRoot 'logs\pick-place-result.json'
    if (-not (Test-Path -LiteralPath $resultPath)) { exit 1 }
    $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
    if (-not $result.success) {
        Write-Host "Pick/place incomplete: $($result.reason)"
        exit 1
    }
}
exit $simulationExitCode
