param(
 [Parameter(Mandatory)][string]$Model,
 [string]$Prompt='The capital of France is',
 [string]$Engine,
 [int]$Tokens=64,
 [int]$Context=512,
 [switch]$Compare,
 [switch]$Reverse,
 [switch]$Interactive,
 [string]$Report,
 [string]$Device='cpu',
 [double]$Temperature=0,
 [int]$TopK=0,
 [int]$Seed=711,
 [switch]$Int8,
 [string]$ExportVlm
)
$ErrorActionPreference='Stop'
$backends="$env:USERPROFILE/.lmstudio/extensions/backends"
$previous=$env:Path
try{
 $opts=@('-B',"$PSScriptRoot/retorch.py",$Model,"--prompt=$Prompt",'--tokens',$Tokens,'--context',$Context)
 if([IO.Path]::GetExtension($Model) -eq '.gguf'){
  if(!$Engine){
   $Engine="$backends/llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.45.0/llama-server.exe"
  }
  if(!(Test-Path -LiteralPath $Engine -PathType Leaf)){throw 'Supply -Engine with a compatible llama-server.exe'}
  $vendor="$backends/vendor/win-llama-cuda12-vendor-v2"
  if(Test-Path -LiteralPath $vendor){$env:Path="$vendor;$previous"}
 }
 if($Engine){$opts+=@('--engine',$Engine)}
 $opts+=@('--device',$Device,'--temperature',$Temperature.ToString([Globalization.CultureInfo]::InvariantCulture),'--top-k',$TopK,'--seed',$Seed)
 if($Int8){$opts+='--int8'}
 if($ExportVlm){$opts+=@('--export-vlm',$ExportVlm)}
 if($Interactive){$opts+='--interactive'}
 if($Compare){$opts+='--compare'}
 if($Reverse){$opts+='--reverse'}
 if($Report){$opts+=@('--out',$Report)}
 python @opts
 if($LASTEXITCODE){throw 'Inference failed'}
}finally{$env:Path=$previous}
