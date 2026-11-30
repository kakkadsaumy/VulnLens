# Runs the laptop experiments one after another. Safe to stop (Ctrl+C) and start again: finished runs are skipped,
# interrupted runs resume from their last checkpoint.
# Usage (PowerShell):   cd C:\vulnlens ; .\run_queue.ps1
$py   = "C:\vulnlens\venv\Scripts\python.exe"
$data = "C:\vulnlens\data"
$runs = "C:\vulnlens\runs"
New-Item -ItemType Directory -Force $runs | Out-Null

function Run-One($name, $extra) {
    if (Test-Path "$runs\$name\metrics.json") { Write-Host "skip $name (already finished)"; return }
    Write-Host "=== starting $name at $(Get-Date)"
    & $py "C:\vulnlens\vulnlens_final.py" --data $data --out "$runs\$name" --resume @extra 2>&1 | Tee-Object -FilePath "$runs\$name.log" -Append
    Write-Host "=== finished $name at $(Get-Date)"
}

# L1: identifier abstraction (does the model rely on project-specific names?)
Run-One "l1_abs_ht512_e4" @("--trunc","headtail","--max_len","512","--epochs","4","--bs","8","--grad_accum","2","--abstract","--stop_after_min","170")
# L2: longer context, 1024 tokens (small batches + checkpointing to fit 8 GB)
Run-One "l2_ht1024_e3" @("--trunc","headtail","--max_len","1024","--epochs","3","--bs","2","--grad_accum","8","--grad_ckpt","--eval_bs","8","--stop_after_min","200")
Write-Host "ALL DONE"
