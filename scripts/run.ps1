param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('fm', 'baseline', 'point_transformer', 'p4transformer')]
    [string]$Pipeline,

    [Parameter(Mandatory = $true)]
    [ValidateSet('reb3d', 'mmfi', 'mmbody')]
    [string]$Dataset,

    [ValidateSet('train', 'test')]
    [string]$Mode = 'train',

    [ValidateSet('stage1', 'stage2')]
    [string]$Stage,

    [switch]$DryRun
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Arguments = @(
    (Join-Path $ProjectRoot 'scripts/run_experiment.py'),
    '--config', (Join-Path $ProjectRoot 'configs/main.yaml'),
    '--pipeline', $Pipeline,
    '--dataset', $Dataset,
    '--mode', $Mode
)
if ($Stage) { $Arguments += @('--stage', $Stage) }
if ($DryRun) { $Arguments += '--dry-run' }
python @Arguments

