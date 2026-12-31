# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
versions follow [semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Live prefill and decode rates in the footer and separate 60-second graphs on Profiles.
- Current log throughput in `brain status` and a `brain doctor` command for terminal diagnostics.

### Changed

- The window defaults to software rendering (llvmpipe, CPU, no VRAM) and uses the `brain.desktop` app ID; `intel`, `nvidia` and `auto` remain selectable.
- Labelled pixel icons, charcoal panels and a consistent blue and peach palette distinguish
  prefill from decode. Selecting a profile saves the default immediately.
- Server polling runs independently of GPU probes, diagnostics and shutdown.

### Fixed

- Handle unloaded models, missing timings, counter resets and stale progress reports.
- Match running profiles by draft head and detect changes to launch settings.
- Keep CLI overrides when saving a profile.
- Account for driver reservations and other GPU processes when reporting free VRAM.
- Follow new log lines and keep cleared entries hidden without truncating the server log.
- Restore the pixel font and window title.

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
