param([string]$Python="python.exe",[ValidateSet('bonsai','qwen','experts','individual','sostenida','todo')][string]$Prueba='todo')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8='1'
$folder="repeticion-"+(Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Name $folder | Out-Null
if($Prueba -in 'todo','experts'){
    .\experts.exe .\model\Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf > "$folder\experts.jsonl"
    if ($LASTEXITCODE){throw 'Falló la prueba de expertos'}
    & $python summary.py "$folder/experts"
    if ($LASTEXITCODE){throw 'Falló la validación de expertos'}
}
foreach ($tag in 'bonsai','qwen','individual','sostenida'){
    if ($Prueba -in 'todo',$tag){
        $model=if ($tag -eq 'bonsai') {'bonsai'} else {'qwen'}
        $job=(Get-Content -Raw "$tag.cmdline.txt").Trim().Split(' ')
        $panelArgs=$job[2..($job.Count-1)]
        & $python run.py "$folder/$tag" $model @panelArgs
        if ($LASTEXITCODE){throw "Falló la prueba $tag"}
        & $python summary.py "$folder/$tag"
        if ($LASTEXITCODE){throw "Falló la validación de $tag"}
    }
}
Write-Output "Resultados guardados en $folder"
