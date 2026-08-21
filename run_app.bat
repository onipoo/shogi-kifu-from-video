@echo off
cd /d "%~dp0"
python shogi_kifu_app.py
if errorlevel 1 pause
