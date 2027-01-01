param(
 [Parameter(Mandatory)][string]$Model,
 [string]$Prompt='The capital of France is',
 [string]$Engine,
 [int]$Tokens=64,
 [int]$Context=512,
 [switch]$Compare,
 [switch]$Reverse,
 [string]$Report
)
$ErrorActionPreference='Stop'
$backends="$env:USERPROFILE/.lmstudio/extensions/backends"
if(!$Engine){
 $Engine="$backends/llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.45.0/llama-server.exe"
}
if(!(Test-Path -LiteralPath $Engine -PathType Leaf)){throw 'Supply -Engine with a compatible llama-server.exe'}
$previous=$env:Path
try{
 $vendor="$backends/vendor/win-llama-cuda12-vendor-v2"
 if(Test-Path -LiteralPath $vendor){$env:Path="$vendor;$previous"}
 $opts=@('-B',"$PSScriptRoot/retorch.py",$Model,'--engine',$Engine,"--prompt=$Prompt",'--tokens',$Tokens,'--context',$Context)
 if($Compare){$opts+='--compare'}
 if($Reverse){$opts+='--reverse'}
 if($Report){$opts+=@('--out',$Report)}
 python @opts
 if($LASTEXITCODE){throw 'Inference failed'}
}finally{$env:Path=$previous}
