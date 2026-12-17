#!/usr/bin/env bash
#
# Install brain: the binary, the icon and the entry in the menu.
#
#   ./install.sh              build it, then install it
#   ./install.sh --no-build   install what is already built
#   ./install.sh --uninstall  take it all away again
#
# Everything goes under ~/.local by default. Change that with PREFIX:
#
#   PREFIX=/usr/local ./install.sh
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

prefix="${PREFIX:-$HOME/.local}"
bin_dir="$prefix/bin"
icon_dir="$prefix/share/icons/hicolor"
app_dir="$prefix/share/applications"
icon_out="$here/assets/icons"

build=1
uninstall=0

for arg in "$@"; do
    case "$arg" in
        --no-build) build=0 ;;
        --uninstall) uninstall=1 ;;
        -h|--help)
            sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "install: '$arg' is not a flag I know" >&2
            echo "install: the flags are: --no-build, --uninstall, --help" >&2
            exit 1
            ;;
    esac
done

say() { printf '  %s\n' "$*"; }

# ---------------------------------------------------------------------------
# taking it away
# ---------------------------------------------------------------------------

if [ "$uninstall" -eq 1 ]; then
    echo "install: taking brain away"
    rm -f "$bin_dir/brain" "$app_dir/brain.desktop"
    rm -f "$icon_dir"/*/apps/brain.png "$icon_dir/scalable/apps/brain.svg"
    rmdir "$icon_dir"/*/apps "$icon_dir"/scalable/apps 2>/dev/null || true

    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$app_dir" >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -f -t "$icon_dir" >/dev/null 2>&1 || true
    fi

    say "the binary, the icon and the menu entry are gone"
    say "the fish function was left alone (it still falls back to the build)"
    exit 0
fi

# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

if [ "$build" -eq 1 ]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "install: cargo is not on the path - build it by hand with" >&2
        echo "install:   cd $here && cargo build --release" >&2
        echo "install: and then run this script with --no-build" >&2
        exit 1
    fi
    echo "install: building (this takes a while the first time)"
    ( cd "$here" && cargo build --release )
else
    echo "install: using the build that is already there"
fi

binary="$here/target/release/brain"
if [ ! -x "$binary" ]; then
    echo "install: there is no binary at $binary" >&2
    echo "install: build it first: cd $here && cargo build --release" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# the icon
# ---------------------------------------------------------------------------

if [ ! -f "$icon_out/brain-48.png" ] && command -v rsvg-convert >/dev/null 2>&1; then
    echo "install: making the icons"
    "$here/assets/make-icons.sh" >/dev/null
fi

# ---------------------------------------------------------------------------
# putting it in place
# ---------------------------------------------------------------------------

echo "install: putting it in $prefix"

install -Dm755 "$binary" "$bin_dir/brain"
say "the binary      -> $bin_dir/brain"

for size in 16 24 32 48 64 128 256 512; do
    src="$icon_out/brain-$size.png"
    [ -f "$src" ] || continue
    install -Dm644 "$src" "$icon_dir/${size}x${size}/apps/brain.png"
done
if [ -f "$here/assets/brain.svg" ]; then
    install -Dm644 "$here/assets/brain.svg" "$icon_dir/scalable/apps/brain.svg"
fi
say "the icon        -> $icon_dir/*/apps/brain.png"

# the menu entry: the path of the binary is written into it, so the menu can
# find it even when ~/.local/bin is not on the path of the desktop
desktop="$app_dir/brain.desktop"
mkdir -p "$app_dir"
sed "s|^Exec=.*|Exec=$bin_dir/brain|; s|^TryExec=.*|TryExec=$bin_dir/brain|" \
    "$here/assets/brain.desktop" > "$desktop"
chmod 644 "$desktop"
say "the menu entry  -> $desktop"

# ---------------------------------------------------------------------------
# the caches the desktop keeps
# ---------------------------------------------------------------------------

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$app_dir" >/dev/null 2>&1 && say "the menu cache is fresh"
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "$icon_dir" >/dev/null 2>&1 && say "the icon cache is fresh"
fi

# ---------------------------------------------------------------------------
# the fish function
# ---------------------------------------------------------------------------

fish_dir="$HOME/.config/fish/functions"
if [ -d "$fish_dir" ]; then
    cat > "$fish_dir/brain.fish" <<'FISH'
function brain --description 'The window for the local RustingStrata server (watch, start, stop, profiles, logs, doctor)'
    # The binary lives in ~/.local/bin; the build output is the fallback so a
    # fresh `cargo build --release` in ~/projects/brain is picked up at once.
    set -l bin ~/.local/bin/brain
    if not test -x $bin
        set bin $HOME/projects/brain/target/release/brain
    end
    if not test -x $bin
        echo "brain is not built yet - run: cd ~/projects/brain && cargo build --release" >&2
        return 1
    end
    command $bin $argv
end
FISH
    say "the fish function -> $fish_dir/brain.fish"
fi

echo "install: done"
say "run it with: brain        (or: brain gui --page logs)"
say "the icon is in the menu under 'Brain'"
