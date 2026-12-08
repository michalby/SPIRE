#!/bin/bash
# Pack dist/SPIRE.app (built with `pyinstaller packaging/spire.spec`) into a
# drag-and-drop .dmg: SPIRE.app, a shortcut to /Applications and a read-me.
#
#   packaging/make_dmg.sh [path/to/SPIRE.app]
#
# Writes dist/SPIRE-<version>-<short sha>-macOS-<arch>.dmg and prints its path.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="${1:-$ROOT/dist/SPIRE.app}"
[ -d "$APP" ] || { echo "no app at $APP; build it first: pyinstaller packaging/spire.spec" >&2; exit 1; }

VERSION="$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$ROOT/rust/spire-kernels/Cargo.toml" | head -1)"
SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local)"
ARCH="$(lipo -archs "$APP/Contents/MacOS/spire-gui" 2>/dev/null | tr ' ' '+' || uname -m)"
DMG="$ROOT/dist/SPIRE-${VERSION:-0}-${SHA}-macOS-${ARCH}.dmg"

# Ad-hoc sign: Apple Silicon refuses to run unsigned code.
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/SPIRE.app"
ln -s /Applications "$STAGE/Applications"
cp "$ROOT/packaging/READ_ME_FIRST.txt" "$STAGE/READ ME FIRST.txt"

rm -f "$DMG"
hdiutil create -volname "SPIRE" -srcfolder "$STAGE" -ov -format UDZO -quiet "$DMG"
hdiutil verify -quiet "$DMG"
echo "$DMG"
