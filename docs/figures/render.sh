#!/bin/sh
# Render docs/images/results.png from docs/figures/ (index.jsx + results.json) with Remotion.
#   sh docs/figures/render.sh <node_modules of an existing Remotion project>
# Remotion is not a dependency of this repo: pass any node_modules folder that has remotion and @remotion/cli
# (4.x). The render happens in a temporary folder that links to it; nothing is installed or changed there.
set -e
MODULES="${1:?usage: sh docs/figures/render.sh <path to node_modules with remotion + @remotion/cli>}"
[ -f "$MODULES/remotion/package.json" ] || { echo "no remotion package in $MODULES" >&2; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WORK="${TMPDIR:-/tmp}/mindsearch-figure"
unlink_modules() {
  # remove only the link, never what it points at
  if [ -e "$WORK/node_modules" ] || [ -L "$WORK/node_modules" ]; then
    if command -v cmd >/dev/null 2>&1; then cmd //c rmdir "$(cygpath -w "$WORK/node_modules")"; else rm "$WORK/node_modules"; fi
  fi
}
unlink_modules
rm -rf "$WORK" && mkdir -p "$WORK/src"
cp "$HERE/index.jsx" "$HERE/results.json" "$WORK/src/"
if command -v cmd >/dev/null 2>&1; then
  cmd //c mklink //J "$(cygpath -w "$WORK/node_modules")" "$(cygpath -w "$MODULES")" >/dev/null   # Windows junction
else
  ln -s "$MODULES" "$WORK/node_modules"
fi
(cd "$WORK" && npx remotion still src/index.jsx Results "$REPO/docs/images/results.png" --scale=2 --log=error)
unlink_modules
echo "wrote $REPO/docs/images/results.png"
