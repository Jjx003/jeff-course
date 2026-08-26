# Build the textbook PDF via Docker. Run from the textbook directory.
#   ./build.ps1
$ErrorActionPreference = "Stop"

docker build -t jeff-textbook-tex .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# tr strips CRLF in case git/Windows rewrote line endings in build.sh
docker run --rm -v "${PWD}:/work" jeff-textbook-tex `
  bash -c "tr -d '\r' < build.sh > /tmp/build.sh && bash /tmp/build.sh"
exit $LASTEXITCODE
