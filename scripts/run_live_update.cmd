@echo off
rem Called by Windows Task Scheduler: Mon-Fri 16:50 (intraday) and Fri 18:00 (--close).
rem Output is appended to output\live_update.log.
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
"C:\Users\opsuser\AppData\Local\Programs\Python\Python313\python.exe" -W ignore -m skills.live_update %* >> output\live_update.log 2>&1
