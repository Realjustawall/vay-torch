param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force $Out|Out-Null
$flags=@('-O3','-mavx2','-mfma','-fno-math-errno','-s')
gcc @flags -municode "$PSScriptRoot/vaytorch.c" -o "$Out/vaytorch.exe"
if($LASTEXITCODE){throw 'EXE build failed'}
gcc @flags -shared -DLIBRARY "$PSScriptRoot/vaytorch.c" -o "$Out/vaytorch.dll"
if($LASTEXITCODE){throw 'DLL build failed'}
