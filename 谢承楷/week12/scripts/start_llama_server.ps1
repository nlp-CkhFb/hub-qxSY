# 启动多槽位并发本地 llama-server（支持主 Agent + 2 Subagent 同时推理）
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $Root ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $kv = $line.Split("=", 2)
            $k = $kv[0].Trim()
            $v = $kv[1].Trim().Trim('"').Trim("'")
            if (-not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

$ServerExe = $env:LLAMA_SERVER_EXE
$ModelPath = $env:LLAMA_MODEL_GGUF
$Port      = if ($env:LLAMA_PORT) { $env:LLAMA_PORT } else { "8081" }
$Parallel  = if ($env:LLAMA_PARALLEL) { $env:LLAMA_PARALLEL } else { "4" }
$CtxSize   = if ($env:LLAMA_CTX_SIZE) { $env:LLAMA_CTX_SIZE } else { "16384" }
$GpuLayers = if ($env:LLAMA_GPU_LAYERS) { $env:LLAMA_GPU_LAYERS } else { "-1" }

if (-not $ServerExe -or -not (Test-Path $ServerExe)) {
    Write-Error "未找到 LLAMA_SERVER_EXE：$ServerExe，请在 .env 中正确配置。"
}
if (-not $ModelPath -or -not (Test-Path $ModelPath)) {
    Write-Error "未找到 LLAMA_MODEL_GGUF：$ModelPath，请在 .env 中正确配置。"
}

Write-Host "正在启动本地并发 llama-server..."
Write-Host "  程序: $ServerExe"
Write-Host "  模型: $ModelPath"
Write-Host "  端口: http://127.0.0.1:$Port | 并发槽位(-np): $Parallel | 总上下文(-c): $CtxSize | GPU层数(-ngl): $GpuLayers"

& $ServerExe `
    -m $ModelPath `
    --host 127.0.0.1 `
    --port $Port `
    -np $Parallel `
    -c $CtxSize `
    -ngl $GpuLayers `
    --jinja
