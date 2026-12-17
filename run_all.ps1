# matimg 一键批量分析（PowerShell 版，中文路径安全）
# 用法：  pwsh -File run_all.ps1 -Scale 0.25
# Scale = 每像素多少微米（标尺 50µm 长 200px -> 0.25）
param(
    [double]$Scale = 1.0,
    [string]$Input = "",
    [string]$Out = ""
)

$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$py   = "C:\Users\qianx\miniconda3\envs\matimg\python.exe"
$script = Join-Path $here "matimg_analyze.py"

if (-not (Test-Path $py)) { Write-Host "[x] 找不到 Python 环境: $py" -ForegroundColor Red; exit 1 }
if ([string]::IsNullOrWhiteSpace($Input)) { $Input = Join-Path $root "SRTP图片" }
if ([string]::IsNullOrWhiteSpace($Out))   { $Out   = Join-Path $root "输出" }
if (-not (Test-Path $Input)) { New-Item -ItemType Directory -Path $Input -Force | Out-Null }

function Step($n, $title, $argv) {
    Write-Host "==== $n $title ====" -ForegroundColor Cyan
    & $py $script @argv
}

Step "1/5" "尺寸与分布统计 (scale=$Scale µm/px)" @("size","-i",$Input,"-o",$Out,"--scale",$Scale,"--unit","um","--split")
Step "2/5" "相含量 / 孔隙率"                    @("phase","-i",$Input,"-o",$Out,"--classes","3")
Step "3/5" "缺陷与裂纹"                          @("defect","-i",$Input,"-o",$Out,"--method","manual","--manual","0.2","--min-size","30")
Step "4/5" "批量标注出图"                        @("annotate","-i",$Input,"-o",$Out,"--scale",$Scale,"--contour")
Step "5/5" "谱图寻峰（有 csv/txt 才执行）"        @("xrd","-i",$Input,"-o",$Out)

Write-Host ""
Write-Host "全部完成，结果目录：$Out" -ForegroundColor Green
