# Download only seven fixed public CC BY 4.0 archives into the ignored local
# staging directory. On Windows run from the repository root. Transfer these
# original archives to the corresponding A800 deployment path for processing.
# Documentation, attribution and split definitions live in docs/selective_uci.md.
$ErrorActionPreference = "Stop"
$Target = Join-Path (Split-Path -Parent $PSScriptRoot) "_tmp_scripts/rars_uci"
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$Archives = @(
    @{Id = 2; Uri = "https://archive.ics.uci.edu/static/public/2/adult.zip"
      Sha = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"},
    @{Id = 26; Uri = "https://archive.ics.uci.edu/static/public/26/connect%2B4.zip"
      Sha = "81cc51ce1556f1f927bf0d6f3f16f61e277bb8647c5a49426d272b792a30a205"},
    @{Id = 31; Uri = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
      Sha = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"},
    @{Id = 158; Uri = "https://archive.ics.uci.edu/static/public/158/poker%2Bhand.zip"
      Sha = "c18333f541b344effb8f446c30f398634d1d045e7b991f3c3399e69af940c4c9"},
    @{Id = 199; Uri = "https://archive.ics.uci.edu/static/public/199/miniboone%2Bparticle%2Bidentification.zip"
      Sha = "af4573ca81797ca1c5bfc623f0fdf26ed07e626e2717c322224f96e8795f8752"},
    @{Id = 229; Uri = "https://archive.ics.uci.edu/static/public/229/skin%2Bsegmentation.zip"
      Sha = "8556117952ed3f23231e8bb10ef5dec037f30f632c71aaf0b5fa16e6493002e7"},
    @{Id = 367; Uri = "https://archive.ics.uci.edu/static/public/367/dota2%2Bgames%2Bresults.zip"
      Sha = "5bf3d2fe75c55ffba506f4aaee0d88684aa8e651f622ff32a0ec7928ae476717"}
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
