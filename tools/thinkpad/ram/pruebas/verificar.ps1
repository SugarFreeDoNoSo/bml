param([switch]$SoloVista,[switch]$SoloMotores)
$ErrorActionPreference='Stop'
$homeApp=Split-Path -LiteralPath $PSScriptRoot
$compiler=Join-Path $homeApp 'compilar.ps1'
$test=Join-Path $homeApp 'Verificar.exe'
$failure=Join-Path $PSScriptRoot 'fallo.txt'
if($SoloVista -and $SoloMotores){throw 'Elige solo una prueba individual'}
& $compiler -SoloInterfaz -Pruebas
if($LASTEXITCODE){throw 'No se pudo compilar la prueba'}
function Invoke-ChatVerification([string]$Option,[string]$Log){
    $path=Join-Path $PSScriptRoot $Log
    if(Test-Path -LiteralPath $failure){Remove-Item -LiteralPath $failure}
    $settings=@{FilePath=$test;WindowStyle='Hidden';PassThru=$true}
    if($Option){$settings.ArgumentList=$Option}
    $process=Start-Process @settings
    $process.WaitForExit()
    $last=Get-Content -LiteralPath $path -Tail 1 -Encoding UTF8
    if($process.ExitCode -ne 0 -or $last -ne 'FIN' -or (Test-Path -LiteralPath $failure)){
        if(Test-Path -LiteralPath $failure){Get-Content -LiteralPath $failure -Encoding UTF8 -TotalCount 2}
        throw "Fallo de interfaz en $Log"
    }
    $count=@(Get-Content -LiteralPath $path -Encoding UTF8 | Where-Object { $_ -match '^OK ' }).Count
    Write-Output "OK $Log ($count comprobaciones)"
}
if(-not $SoloMotores){Invoke-ChatVerification '--layout' 'ventana.log'}
if(-not $SoloVista){Invoke-ChatVerification '--motores' 'motores.log'}
if(-not $SoloVista -and -not $SoloMotores){Invoke-ChatVerification '' 'interfaz.log'}
