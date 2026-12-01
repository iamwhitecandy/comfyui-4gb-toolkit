@echo off
cd /d "%~dp0"
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --enable-manager --preview-method auto --vram-headroom 0.3
echo.
echo If ComfyUI did not start try updating your Nvidia Drivers or installing VC Redist: https://aka.ms/vc14/vc_redist.x64.exe
pause
