# Download only six fixed public CC BY 4.0 archives into the ignored local
# staging directory. On Windows run from the repository root. Transfer these
# original archives to the corresponding A800 deployment path for processing.
# Documentation, attribution and split definitions live in docs/selective_extension.md.
$ErrorActionPreference = "Stop"
$Target = Join-Path (Split-Path -Parent $PSScriptRoot) "_tmp_scripts/rars_external"
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$Archives = @(
    @{Id = 117; Uri = "https://archive.ics.uci.edu/static/public/117/census%2Bincome%2Bkdd.zip"
      Sha = "54fd206becffcfaf099544c3938c681d64a65709800c94c00a4fba0a00df10c9"},
    @{Id = 310; Uri = "https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip"
      Sha = "893512b82dfd7a7c345d84195b1c8019fbca0fa0d7820ce491ce5aa45ec3782f"},
    @{Id = 848; Uri = "https://archive.ics.uci.edu/static/public/848/secondary%2Bmushroom%2Bdataset.zip"
      Sha = "722ccc235bdcb3316cf02f78d0389f2b0c8d2e32822b1a951dfa910ac82959a1"},
    @{Id = 372; Uri = "https://archive.ics.uci.edu/static/public/372/htru2.zip"
      Sha = "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379"},
    @{Id = 602; Uri = "https://archive.ics.uci.edu/static/public/602/dry%2Bbean%2Bdataset.zip"
      Sha = "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"},
    @{Id = 227; Uri = "https://archive.ics.uci.edu/static/public/227/nomao.zip"
      Sha = "a24c26b532588da9b25c0939cd47d8918400c345679e71b02512e2623ebaa577"}
)
foreach ($Record in $Archives) {
    $File = Join-Path $Target ("uci_" + $Record.Id + ".zip")
    if (-not (Test-Path -LiteralPath $File)) {
        curl.exe --fail --location --silent --show-error --proto "=https" --proto-redir "=https" --output $File $Record.Uri
        if ($LASTEXITCODE -ne 0) { throw "Archive download failed for UCI $($Record.Id)" }
    }
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLower() -ne $Record.Sha) {
        throw "Different archive for UCI $($Record.Id). Existing files are not replaced."
    }
    Write-Output $File
}
