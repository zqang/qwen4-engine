# Kill q4e test processes on alvin-desktop. Processes started over ssh are not in the hold job's Job Object, so the
# hold's cancel does not stop them. The live service (llama-server on port 25082) is never touched, and neither are
# CPU-only runs ("-dev none", "--mode cpu"), which hold no GPU memory.
$names = 'q4e.exe','q4e_test.exe','refdump.exe','llama-perplexity.exe','llama-tokenize.exe','llama-server.exe'
Get-CimInstance Win32_Process | Where-Object {
  $names -contains $_.Name -and -not ($_.Name -eq 'llama-server.exe' -and $_.CommandLine -match '--port\s+25082') -and
  $_.CommandLine -notmatch '-dev none|--mode cpu'
} | ForEach-Object { Write-Output "kill $($_.ProcessId) $($_.Name)"; taskkill /T /F /PID $_.ProcessId | Out-Null }
