# Contributing to brain

Thanks for looking at it. `brain` is a small window around a local LLM server: it watches
the model and the machine, and it starts and stops the server. Everything happens on the
machine it runs on - there is no server of ours, no account and no telemetry.

## What would help

- a **bug**: what you did, what you expected, what happened, and the output of
  `brain doctor` if the window would not open
- a **question**: whether it is about the server, the card or the window
- a **patch**: the smaller the better, and with a line about why

## Working on it

The window is written in Rust on [GPUI](https://gpui.rs) and the
[GPUI Kit](https://gpui-kit.com). The server it watches is
[RustingStrata](https://github.com/), which is a separate project.

```bash
git clone https://github.com/MdRezaV/brain.git
cd brain
cargo build            # the debug build
cargo test             # the unit tests
cargo clippy --all-targets
cargo fmt
./install.sh           # the release build, into ~/.local
```

Two things are worth knowing before you change the window:

- the palette and the fonts live in `src/theme.rs`; the colours are named after what they
  mean, not after how they look
- the look of the window is deliberate: square corners, a pixel face and one accent colour.
  Please keep it that way - a new colour has to earn its place

## The font

The window is set in [Geist Pixel](https://github.com/vercel/geist-font), which is not
installed by the app. `assets/font/patch-geist-pixel.py` gives each variant of the font its
own family name so that the font database can find it. The fonts themselves are not in this
repository - they are released by Vercel under the SIL Open Font License.

## The pull request

- one thing at a time
- `cargo fmt` and `cargo clippy --all-targets` are clean
- the tests pass
- a screenshot of the window if the look changed

## The license

By sending a patch you agree that it goes under the [MIT license](LICENSE) of this project.
