# Build a volume via Docker. Run from the volume directory:
#   ../shared/build.ps1            (full book)
#   ../shared/build.ps1 ch03       (one chapter preview)
$ErrorActionPreference = "Stop"
$shared = Join-Path $PSScriptRoot "."
docker build -t learning-machines-tex $shared
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$series = Split-Path $PWD -Parent
$vol = Split-Path $PWD -Leaf
docker run --rm -v "${series}:/series" -w "/series/$vol" learning-machines-tex `
  bash -c "tr -d '\r' < ../shared/build.sh > /tmp/build.sh && bash /tmp/build.sh $args"
exit $LASTEXITCODE
