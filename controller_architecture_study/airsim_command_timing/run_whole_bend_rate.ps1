param(
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Binary,
    [switch]$TurnScore,
    [switch]$ContinueTurnScore,
    [switch]$WholeTurnModels,
    [switch]$RepeatBendModels,
    [string]$Python = 'F:/Airsim/AirSim/PythonClient/.venv/Scripts/python.exe',
    [string]$PlotPython = 'D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$Output = (Resolve-Path -LiteralPath $Output).Path
$module = 'controller_architecture_study.airsim_command_timing.run_whole_bend_rate'
if ($ContinueTurnScore) { $TurnScore = $true }
if ($TurnScore) { $module = 'controller_architecture_study.airsim_command_timing.run_turn_score' }
$attempts = if ($TurnScore) { 'repeatability' } else { 'preflight' }
$plotOutput = $Output
$terminal = "$Output/terminal.log"
if ($ContinueTurnScore) {
    $attempts = 'continuation'
    $plotOutput = "$Output/continuation"
    $terminal = "$Output/continuation_terminal.log"
}
if ($WholeTurnModels) {
    if ($TurnScore) { throw 'Choose a single experiment' }
    $module = 'controller_architecture_study.airsim_command_timing.run_turn_models'
}
if ($RepeatBendModels) {
    if ($TurnScore -or $WholeTurnModels) { throw 'Choose a single experiment' }
    $module = 'controller_architecture_study.airsim_command_timing.repeat_bend_models'
    $attempts = 'formal'
}
if (Test-Path -LiteralPath "$Output/$attempts") { throw 'Result directory already has attempts' }
$processes = ssh -o BatchMode=yes -o ConnectTimeout=5 vitis-vm 'ssh -o BatchMode=yes -o ConnectTimeout=5 axu3egb ps'
if ($LASTEXITCODE -ne 0) { throw 'Board not reachable through Vitis' }
if ($processes -match 'ps_central_admission|pool237_runner|ps_onboard|ps_adaptive|ps_obligation|tail_recovery|benchmark_segments') {
    throw 'Board has an active experiment'
}
if (-not $Binary -and (Test-Path -LiteralPath "$Output/board_binary.txt")) {
    $Binary = (Get-Content -LiteralPath "$Output/board_binary.txt" -Raw).Trim()
}
if (-not $Binary) {
    $expected = (Get-Content -LiteralPath "$Output/arm_build/SHA256SUMS.txt").Split(' ')[0]
    $actual = (Get-FileHash -LiteralPath "$Output/arm_build/ps_central_admission").Hash.ToLowerInvariant()
    if ($expected -cne $actual) { throw 'Local ARM binary checksum failed' }
    $work = ssh -o BatchMode=yes vitis-vm 'mktemp -d /tmp/tcs_whole_bend_upload_XXXXXX'
    if ($LASTEXITCODE -ne 0 -or $work -notmatch '^/tmp/tcs_whole_bend_upload_[A-Za-z0-9]+$') {
        throw 'Could not create the Vitis upload directory'
    }
    scp -o BatchMode=yes "$Output/arm_build/ps_central_admission" "$Output/arm_build/SHA256SUMS.txt" "vitis-vm:${work}/"
    if ($LASTEXITCODE -ne 0) { throw 'Could not upload the verified ARM binary to Vitis' }
    $install = ssh -o BatchMode=yes vitis-vm 'ssh -o BatchMode=yes axu3egb "mktemp -d /home/root/tcs_whole_bend_XXXXXX"'
    if ($LASTEXITCODE -ne 0 -or $install -notmatch '^/home/root/tcs_whole_bend_[A-Za-z0-9]+$') {
        throw 'Could not create the dedicated board directory'
    }
    ssh -o BatchMode=yes vitis-vm "cd $work && sha256sum -c SHA256SUMS.txt && chmod 755 ps_central_admission && scp -p -o BatchMode=yes ps_central_admission SHA256SUMS.txt axu3egb:${install}/"
    if ($LASTEXITCODE -ne 0) { throw 'Could not copy the binary to the board' }
    $Binary = "$install/ps_central_admission"
}
if ($Binary -notmatch '^/home/root/tcs_whole_bend_[A-Za-z0-9]+/ps_central_admission$') {
    throw 'Use the dedicated board binary for this study'
}
$boardDir = $Binary.Substring(0,$Binary.LastIndexOf('/'))
ssh -o BatchMode=yes vitis-vm "ssh -o BatchMode=yes axu3egb 'cd $boardDir && sha256sum -c SHA256SUMS.txt && cat SHA256SUMS.txt'" |
    Tee-Object -FilePath "$Output/board_run_verify.log"
if ($LASTEXITCODE -ne 0) { throw 'Board binary checksum failed' }
$Binary | Set-Content -LiteralPath "$Output/board_binary.txt"
& $Python -m $module check-board $Output --binary $Binary |
    Tee-Object -FilePath "$Output/board_calendar_check.log"
if ($LASTEXITCODE -ne 0) { throw 'Board tables differ from the frozen plan' }
if (Get-NetTCPConnection -State Listen -LocalPort 41593 -ErrorAction SilentlyContinue) { throw '41593 is occupied' }
$blocks = if ($TurnScore -or $WholeTurnModels -or $RepeatBendModels) { (Resolve-Path "$Output/Blocks_audit").Path } else {
    (Resolve-Path 'controller_architecture_study/results/central_partial_offload_20261201_002/Blocks_hold').Path
}
$flags = ('"{0}/Blocks.uproject" /Game/FalconEmpty -game -unattended -RenderOffscreen -nosound -ResX=640 -ResY=400 -settings="{0}/diagnostic_settings.json"' -f $blocks)
$sim = Start-Process -PassThru -WindowStyle Hidden -FilePath 'E:/epicGamesStrg/UE_4.27/Engine/Binaries/Win64/UE4Editor.exe' -ArgumentList $flags
try {
    for ($i = 0; $i -lt 48; $i++) {
        $listener = Get-NetTCPConnection -State Listen -LocalPort 41593 -ErrorAction SilentlyContinue |
            Where-Object OwningProcess -eq $sim.Id
        if ($listener) { break }
        if ($sim.HasExited) { throw 'Blocks exited before listening' }
        Start-Sleep -Milliseconds 700
    }
    if (-not $listener) { throw 'Blocks readiness timed out' }
    if ($ContinueTurnScore) { $module = 'controller_architecture_study.airsim_command_timing.continue_turn_score' }
    & $Python -u -m $module run $Output --binary $Binary | Tee-Object -FilePath $terminal
    if ($LASTEXITCODE -ne 0) { throw 'Flight runner failed. Keep the raw files and terminal log' }
} finally {
    if (-not $sim.HasExited) { Stop-Process -InputObject $sim -ErrorAction SilentlyContinue }
}
if (-not ($WholeTurnModels -or $RepeatBendModels) -and (Test-Path -LiteralPath "$plotOutput/comparison.json")) {
    $plot = @'
import runpy
import sys
sys.path.append(sys.argv.pop(1))
runpy.run_module('controller_architecture_study.airsim_command_timing.'+sys.argv.pop(1),run_name='__main__')
'@
    $packages = Join-Path (Split-Path (Split-Path $Python)) 'Lib/site-packages'
    $plotModule = if ($TurnScore) { 'plot_turn_score' } else { 'plot_whole_bend_rate' }
    $plot | & $PlotPython - $packages $plotModule $plotOutput
    if ($LASTEXITCODE -ne 0) { throw 'Flights saved. Offline plots need a compatible Matplotlib environment' }
}
