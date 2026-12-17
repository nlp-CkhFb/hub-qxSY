@echo off
REM ============================================================
REM  AI 鸡蛋雷达（week10）一键运行
REM  用法：run.bat [问题]
REM  不带问题 = 用默认问题「近期有哪些 AI 平台在发免费额度」
REM ============================================================
setlocal
set PY=F:\Miniconda3\envs\hf\python.exe
set AGENT_DIR=F:\workbuddy\week10\agent

cd /d %AGENT_DIR%

if "%~1"=="" (
  "%PY%" main.py
) else (
  "%PY%" main.py "%~1" --max-steps 8
)
endlocal
