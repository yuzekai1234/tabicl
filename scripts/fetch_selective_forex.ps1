# Stage only the 27 public OpenML files listed in docs/selective_forex_plan.md.
# Run in Windows PowerShell from the repo root. Source data stays ignored.
$ErrorActionPreference = "Stop"
$Target = Join-Path (Split-Path -Parent $PSScriptRoot) "_tmp_scripts/rars_forex"
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$Ids = @(
    41709, 41712, 41715, 41723, 41739, 41742, 41759, 41768,
    41777, 41779, 41780, 41787, 41805, 41816, 41820, 41825,
    41828, 41835, 41842, 41851, 41856, 41873, 41879, 41881,
    41883, 41884, 41893
)
foreach ($Number in $Ids) {
    $File = Join-Path $Target ("dataset_" + $Number + ".arff")
    if (-not (Test-Path -LiteralPath $File)) {
        $Url = "https://data.openml.org/datasets/0004/$Number/dataset_$Number.arff"
        curl.exe --fail --location --silent --show-error --proto "=https" --proto-redir "=https" --retry 2 --max-time 60 --output $File $Url
        if ($LASTEXITCODE -ne 0) { throw "Missing OpenML $Number" }
    }
    if ((Get-Item -LiteralPath $File).Length -lt 1000000) { throw "Short OpenML $Number" }
    $Digest = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLower()
    Write-Output "$Number $Digest"
}
