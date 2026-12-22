$ErrorActionPreference = 'Continue'
$csv = 'A:\qwen4-lora\logs\gpu-bench-smi.csv'
Remove-Item $csv -Force -ErrorAction SilentlyContinue
$sampler = Start-Job -ScriptBlock {
  param($outCsv)
  "ts,gpu_pct,mem_pct,mem_used_mib,mem_total_mib,power_w,temp_c" | Out-File -FilePath $outCsv -Encoding utf8
  for ($i = 0; $i -lt 400; $i++) {
    $line = nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits
    "$(Get-Date -Format 'HH:mm:ss'),$line" | Out-File -FilePath $outCsv -Append -Encoding utf8
    Start-Sleep -Seconds 3
  }
} -ArgumentList $csv
try {
  powershell -NoProfile -ExecutionPolicy Bypass -File 'A:\qwen4-lora\run-training.ps1' -Force -Continuous -MaxRounds 2
} finally {
  Stop-Job $sampler -ErrorAction SilentlyContinue
  Remove-Job $sampler -Force -ErrorAction SilentlyContinue
  "BENCH_DONE $(Get-Date -Format 'o')" | Out-File -FilePath 'A:\qwen4-lora\logs\gpu-bench-done.txt' -Encoding utf8
}
