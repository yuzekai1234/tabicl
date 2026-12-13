# Only public UCI files listed in docs/selective_structure_plan.md.
# Run from the Windows repository. Verify hashes during A800 registration.
$ErrorActionPreference = "Stop"
$Target = Join-Path (Split-Path -Parent $PSScriptRoot) "_tmp_scripts/rars_structure"
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$Sources = @(
    "19/car%2Bevaluation",
    "22/chess%2Bking%2Brook%2Bvs%2Bking%2Bpawn",
    "23/chess%2Bking%2Brook%2Bvs%2Bking",
    "76/nursery",
    "101/tic%2Btac%2Btoe%2Bendgame"
)
foreach ($Source in $Sources) {
    $Id = $Source.Split("/")[0]
    $File = Join-Path $Target ("uci_" + $Id + ".zip")
    if (-not (Test-Path -LiteralPath $File)) {
        $Url = "https://archive.ics.uci.edu/static/public/$Source.zip"
        curl.exe --fail --location --silent --show-error --proto "=https" --proto-redir "=https" --retry 2 --max-time 60 --output $File $Url
        if ($LASTEXITCODE -ne 0) { throw "Missing UCI $Id" }
    }
    $Digest = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLower()
    Write-Output "$Id $Digest"
}
