@echo off
REM ============================================================
REM  本地 Agent 一键运行脚本
REM  用法：run_agent.bat "你要问的问题"
REM  默认 Function Calling + 离线样例（不联网、不需要 API Key）
REM ============================================================
setlocal
set PY=F:\Miniconda3\envs\hf\python.exe
set AGENT_DIR=F:\workbuddy\week9-agent-local\agent

cd /d %AGENT_DIR%

if "%~1"=="" (
  echo 用法: run_agent.bat "你的问题" [function_call^|cli^|mcp] [max_steps]
  echo 例:   run_agent.bat "茅台现在多少钱"
  exit /b 1
)

set MODE=%~2
if "%MODE%"=="" set MODE=function_call
set MAXSTEPS=%~3
if "%MAXSTEPS%"=="" set MAXSTEPS=8

set TOOLS_MOCK=1
set LLM_BACKEND=local

"%PY%" main.py "%~1" --mode %MODE% --max-steps %MAXSTEPS% --mock
endlocal
