# Dev-loop helper for this setup: code is edited on the Windows laptop, executed on the GPU box.
#   push : copy the working tree (no .venv/.git) to gpu:~/mini-vllm
#   pull : copy lessons/*/results back from the box so plots/metrics get committed locally
# Requires the "gpu" alias in ~/.ssh/config. Usage: powershell -File scripts/sync_gpu.ps1 push|pull
param([Parameter(Mandatory)][ValidateSet("push", "pull")][string]$Direction)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$tgz = Join-Path $env:TEMP "mini-vllm-sync.tgz"
Push-Location $root
try {
    if ($Direction -eq "push") {
        tar -czf $tgz --exclude=.venv --exclude=.git --exclude=__pycache__ --exclude=.pytest_cache --exclude=results .
        scp -q $tgz gpu:/tmp/mini-vllm-sync.tgz
        ssh gpu "mkdir -p ~/mini-vllm && tar -xzf /tmp/mini-vllm-sync.tgz -C ~/mini-vllm && rm /tmp/mini-vllm-sync.tgz"
    } else {
        # single quotes: PowerShell must not expand $(...) locally; the remote bash does it
        ssh gpu 'cd ~/mini-vllm && tar -czf /tmp/mini-vllm-results.tgz $(ls -d lessons/*/results 2>/dev/null)'
        scp -q gpu:/tmp/mini-vllm-results.tgz $tgz
        tar -xzf $tgz -C $root
    }
    Write-Output "sync $Direction ok"
} finally { Pop-Location }
