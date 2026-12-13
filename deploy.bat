@echo off
rem Copies build\q4e.exe to C:\llama\q4e\VERSION\ for svc/llama-gpu (PLAN.md 3.10 and 6, M4). It changes no service:
rem the owner points svc/llama-gpu's command at the copy (steps in chat), and the llama-server command stays in
rem coordinator.toml as a comment for a one-line revert. One file: the CRT is static and the template is in the GGUF.
rem usage (on alvin-desktop, in the project folder): deploy.bat VERSION   e.g. deploy.bat 2026-12-13-c587951
setlocal
if "%~1"=="" (echo usage: deploy.bat VERSION & exit /b 2)
set "DST=C:\llama\q4e\%~1"
if not exist build\q4e.exe (echo build\q4e.exe is missing: run build.bat first & exit /b 1)
if exist "%DST%\q4e.exe" (echo %DST%\q4e.exe exists: use a new VERSION & exit /b 1)
mkdir "%DST%" || exit /b 1
copy /b build\q4e.exe "%DST%\q4e.exe" >nul || exit /b 1
certutil -hashfile "%DST%\q4e.exe" SHA256 | findstr /v ":"
echo Deployed %DST%\q4e.exe
echo Before the switch: NVIDIA Control Panel, Program Settings, add it, "CUDA - Sysmem Fallback Policy" = "Prefer No Sysmem Fallback".
echo Its flags are llama-server's: -c 32768 -np 1 -fa on -ngl 99 -t 6 -ot per_layer_token_embd=CPU --jinja -ncmoe 40
echo   --moe-cache-cpu-share 0.5 -b 2048 -ub 2048 --moe-cache-mib auto --cache-ram 2048 [--spec-type draft-mtp --spec-draft-n-max 1]
