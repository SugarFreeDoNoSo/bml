param([switch]$Configurar)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent)
$env:Path="$PWD\tools\py\cmake\data\bin;$PWD\tools\py\bin;$PWD\tools\w64devkit\bin;"+$env:Path
$revision='0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9'
if (-not (Test-Path -LiteralPath 'ram\ref\.git')) {
    git -c core.longpaths=true clone --quiet --local --no-hardlinks --no-tags .\llama .\ram\ref
    if($LASTEXITCODE){throw 'No se pudo copiar el commit de referencia'}
}
if ((git -C ram/ref rev-parse HEAD) -ne $revision -or (git -C ram/ref status --porcelain --untracked-files=no)) {
    throw 'Se requiere una copia limpia de la misma revision de llama.cpp'
}
# Keep default GGML CPU configuration. Only request the static library.
cmake -S ram/ref -B ram/cpu -G Ninja -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_TYPE=Release *> ram/comparacion/configuracion.log
if($LASTEXITCODE){Get-Content ram/comparacion/configuracion.log -Tail 12;throw 'CMake'}
Get-Content ram/cpu/CMakeCache.txt | Where-Object {$_ -match '^GGML_(OPENMP|OPENMP_ENABLED|NATIVE|CPU_REPACK):'}
if(-not $Configurar){
    cmake --build ram/cpu --target llama -j 5 *> ram/comparacion/compilacion.log
    if($LASTEXITCODE){Get-Content ram/comparacion/compilacion.log -Tail 20;throw 'Compilacion'}
    Get-Item ram/cpu/src/libllama.a
}
