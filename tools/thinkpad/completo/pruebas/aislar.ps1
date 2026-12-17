# Prueba de portabilidad. No escribe ni renombra ningún peso.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Bmlx,
    [Parameter(Mandatory)][string]$Modelo,
    [string]$Origen
)
$ErrorActionPreference='Stop'
$Bmlx=(Resolve-Path -LiteralPath $Bmlx).Path
$Modelo=(Resolve-Path -LiteralPath $Modelo).Path
if($Origen){$Origen=(Resolve-Path -LiteralPath $Origen).Path}
function Get-BmlxFootprint {
    $entries=Get-ChildItem -File -LiteralPath $Modelo -Force | Sort-Object Name
    if($entries.Count -ne 139 -or ($entries|Where-Object Extension -ne '.bmlx')){
        throw 'Se esperaba una carpeta con los 139 archivos BMLX.'
    }
    return (($entries | ForEach-Object {"$($_.Name) $($_.Length) $($_.LastWriteTimeUtc.Ticks)"}) -join "|")
}
$before=Get-BmlxFootprint
$locks=@()
$originalPath=$env:Path
$work=Join-Path ([IO.Path]::GetTempPath()) ('bmlx-'+[guid]::NewGuid().ToString('N'))
$null=New-Item -ItemType Directory -Path $work
Push-Location -LiteralPath $work
try{
    if($Origen){
        # Impide que un motor auxiliar lea los GGUF durante esta prueba.
        $sources=Get-ChildItem -LiteralPath $Origen -Filter 'Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf' -File
        if($sources.Count -ne 3){throw 'Faltan partes del control.'}
        foreach($source in $sources){
            $locks+=[IO.File]::Open($source.FullName,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::None)
        }
    }
    $env:Path="$env:SystemRoot\System32"
    $text='¿Cuál es la capital de Chile? Responde en una frase.'
    $reply=& $Bmlx --modelo $Modelo --pregunta $text --max 24 --huella --json | ConvertFrom-Json
    if($LASTEXITCODE -or $reply.sha256 -ne '36708942f36d17ac152ef52192deb05d4b46466a511a885d44382910927a4d85' -or
        $reply.text -ne 'La capital de Chile es Santiago.'){throw 'Falló el control de inferencia autónoma.'}
    if($before -cne (Get-BmlxFootprint)){throw 'El inventario del modelo cambió.'}
    if(Get-ChildItem -LiteralPath $work -Force){throw 'El motor escribió en el directorio de trabajo.'}
    Write-Output "PASS archivos=139 entradasBloqueadas=$($locks.Count) predicciones=$($reply.logits) sinEscrituras=1"
}finally{
    $env:Path=$originalPath
    foreach($handle in $locks){$handle.Dispose()}
    Pop-Location
    # Directory.Delete sin recursión solo elimina una carpeta vacía.
    if([IO.Directory]::Exists($work) -and ![IO.Directory]::GetFileSystemEntries($work).Length){
        [IO.Directory]::Delete($work)
    }
}
