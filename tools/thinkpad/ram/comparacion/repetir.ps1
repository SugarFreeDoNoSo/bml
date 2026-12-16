param([ValidateSet('rapida','ram','ssd','tarjetas','completa')][string]$Prueba='rapida',[string]$Python)
$ErrorActionPreference='Stop'
if (-not $Python) { $Python='python.exe' }
$prev=$env:BMLX_LOG_DIR
$prevEncoding=$env:PYTHONUTF8
$env:PYTHONUTF8=1
$env:BMLX_LOG_DIR=Join-Path $PSScriptRoot ('serie-'+(Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
try {
    $new=New-Item -ItemType Directory -Path $env:BMLX_LOG_DIR
    Write-Output "Resultados en $($new.FullName)"
    $groups=@()
    if($Prueba -eq 'rapida') { $groups=@('igual:4B') }
    if($Prueba -eq 'ram') { $groups=@('igual:4B','igual:9B','igual:27B') }
    if($Prueba -notin @('ssd','tarjetas')) {
        & $Python -u (Join-Path $PSScriptRoot 'parejas.py') @groups
        if($LASTEXITCODE){throw 'Serie de RAM incompleta'}
    }
    $files=@($groups | ForEach-Object { $_.Replace(':','-')+'.jsonl' })
    if($Prueba -in @('ssd','completa')){
        & $Python -u (Join-Path $PSScriptRoot 'qwen4.py')
        if($LASTEXITCODE){throw 'Serie de Qwen 4 incompleta'}
        if($Prueba -eq 'ssd'){$files+=@('qwen4-mmap.jsonl')}
    }
    if($Prueba -ne 'tarjetas') {
        & $Python (Join-Path $PSScriptRoot 'resumen.py') @files
        if($LASTEXITCODE){throw 'No se validaron las medidas'}
    }
    if($Prueba -in @('tarjetas','completa')){
        & $Python -u (Join-Path $PSScriptRoot 'tarjetas.py')
        if($LASTEXITCODE){throw 'Prueba de la interfaz incompleta'}
    }
} finally {
    $env:BMLX_LOG_DIR=$prev
    $env:PYTHONUTF8=$prevEncoding
}
