# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
versions follow [semantic versioning](https://semver.org/).

## [Unreleased]

### Changed

- the window is drawn on the Intel iGPU, like the rest of the desktop: the NVIDIA card is
  for the model alone and carries no graphics at all, so every MiB of it is the model's
- the window is drawn in pixels: [Geist Pixel](https://github.com/vercel/geist-font) for
  every word, square corners on every panel, row, button and light, and marks that are
  drawn square by square
- the palette is Dark Mocha: a warm, sophisticated dark theme with earthy brown surfaces,
  peach accents and creamy typography - the peach for the things that matter, the gold for the
  second action, and four colours that only ever carry a meaning
- the things that stand off the page stand off it hard: the cards and the buttons sit on a
  block of espresso four pixels down and to the right, with no blur at all
- the switches sweep: the knob moves along the track instead of sitting in a box
- the pages with a list keep their header still and scroll inside the panel
- the window carries the name `brain.desktop`, so the desktop bar shows the mark of the
  app in the task bar and in the switcher

### Fixed

- the doctor called the memory the driver holds a framebuffer for a display, and told the
  user to switch `nvidia-drm` off to get it back. It is neither: the 306 MiB are the
  driver's own overhead, they are held with no display and no graphics stack as well, and
  CUDA sees 3790 MiB of the 4096 MiB either way. The check says so now, and it says how
  much of it can be pushed back (43 MiB, with a key NVIDIA does not support)
- the font family of the window was falling back to the system face
- the window title was empty outside the window itself

## [0.2.0]

### Added

- the Doctor page: the checks of the machine, one row each, with the reason under the name
- the Requests page: every answer the server gave, with the prefill and the decode speed
- the live rate of the server, drawn as a stepped trace
- the model card on the Models page: the memory that is in all, in the model, held by the
  driver and free
- **Make the default**, so the profile can be chosen from the window
- `brain sync`, to write the running context into the opencode config
- `brain models`, to list the models, the adapters and the draft head on the terminal

### Changed

- the profiles are measured, not guessed: the tuner writes the speed into the name of the
  profile and the window shows it
- the server is started with `setsid`, so it survives the window closing

## [0.1.0]

### Added

- the first window: the Profiles page, the start and stop button, the live numbers
- `brain serve`, `brain stop`, `brain status` and `brain profiles` on the terminal
- the opencode config follows the context of the running profile
