# Solo se usa al construir los ejecutables. La aplicación usa las API de Windows.
[CmdletBinding()]
param(
    [string]$Destino=$PSScriptRoot,
    [switch]$Pruebas,
    [switch]$SoloConsola
)
$ErrorActionPreference='Stop'
$Destino=[IO.Path]::GetFullPath($Destino)
$originalPath=$env:Path
Push-Location -LiteralPath $PSScriptRoot
try {
    $local=Join-Path (Split-Path $PSScriptRoot -Parent) 'tools\w64devkit\bin'
    if(Test-Path -LiteralPath "$local\g++.exe"){$env:Path="$local;$originalPath"}
    $compiler=(Get-Command g++.exe -ErrorAction Stop).Source
    $flags=@('-std=c++17','-O3','-DNDEBUG','-mavx2','-mfma','-mf16c','-msse4.2',
        '-ffp-contract=off','-Wall','-Wextra','-Isrc','-municode')
    $libraries=@('-static','-lpsapi','-lbcrypt','-s','-Wl,--no-insert-timestamp')
    $window=@('-lgdi32','-luser32','-lcomctl32','-luxtheme','-ldwmapi')
    [void][IO.Directory]::CreateDirectory($Destino)
    function Build-BmlxBinary([string]$Source,[string]$Output,[string[]]$Extra=@()){
        & $compiler @flags $Source @Extra -o $Output @libraries
        if($LASTEXITCODE){throw "No se pudo compilar $Source."}
    }
    Build-BmlxBinary 'src/pack.cpp' "$Destino\bmlx-pack.exe"
    if($SoloConsola){
        Build-BmlxBinary 'src/main.cpp' "$Destino\bmlx.exe" @('-DBMLX_CONSOLE_ONLY')
    }else{
        $icon=Join-Path $Destino ("icon-"+[guid]::NewGuid().ToString('N')+'.o')
        try{
            windres.exe -J rc -O coff -i src/icon.rc -o $icon
            if($LASTEXITCODE){throw 'No se pudo crear el icono.'}
            Build-BmlxBinary 'src/main.cpp' "$Destino\bmlx.exe" (@($icon)+$window)
        }finally{
            if(Test-Path -LiteralPath $icon){Remove-Item -LiteralPath $icon}
        }
    }
    if($Pruebas){
        [void][IO.Directory]::CreateDirectory("$Destino\pruebas")
        foreach($test in @('probe','verify','autoprueba')){
            Build-BmlxBinary "pruebas/$test.cpp" "$Destino\pruebas\$test.exe"
        }
        if(!$SoloConsola){
            Build-BmlxBinary 'pruebas/ventana.cpp' "$Destino\pruebas\ventana.exe" $window
        }
    }
    Write-Output "Ejecutables de BMLX en $Destino"
}finally{
    $env:Path=$originalPath
    Pop-Location
}
