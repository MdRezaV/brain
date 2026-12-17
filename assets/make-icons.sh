#!/usr/bin/env bash
#
# Make the PNGs of the icon from the master vector.
#
# The vector is the truth; the PNGs are what a desktop wants. Every size is
# rendered from the same file, so they always match.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
svg="$here/brain.svg"
out="$here/icons"

if ! command -v rsvg-convert >/dev/null 2>&1; then
    echo "make-icons: rsvg-convert is needed (librsvg, the package is usually called librsvg)" >&2
    echo "make-icons: on Arch it is: sudo pacman -S librsvg" >&2
    exit 1
fi

mkdir -p "$out"

for size in 16 24 32 48 64 128 256 512; do
    rsvg-convert -w "$size" -h "$size" "$svg" -o "$out/brain-$size.png"
    echo "make-icons: brain-$size.png"
done

echo "make-icons: done - $out"
