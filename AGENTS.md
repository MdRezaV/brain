# AGENTS.md

## Local Install & Client Restart (Required After Changes)

After any code, dependency, installer, or asset change (`src/`, `assets/`, `Cargo.toml`, `Cargo.lock`, `install.sh`), always verify, install locally, and restart the `brain` desktop client on this device:

1. **Verify the change**:
   ```bash
   cargo fmt --check
   cargo clippy --all-targets
   cargo test --locked
   ```
2. **Build and install** using the repository installer (updates `~/.local/bin/brain`, icons, desktop entry, and fish function):
   ```bash
   ./install.sh
   ```
3. **Restart the running `brain` desktop client** without touching the `rustingstrata` LLM server:
   ```bash
   pkill -x brain 2>/dev/null || true
   for _ in $(seq 1 50); do
       pgrep -x brain >/dev/null 2>&1 || break
       sleep 0.1
   done
   setsid -f "$HOME/.local/bin/brain" >/dev/null 2>&1 </dev/null
   sleep 0.5
   pgrep -ax brain
   ```

### Important Guardrails

- **Never run `brain stop`** to restart the client — `brain stop` stops the `rustingstrata` LLM server, not the desktop GUI window.
- **Never use `pkill -f brain`** — matching against full command lines can kill unrelated processes whose arguments or working directories contain `brain` (including this repository path). Always use exact process-name matching (`pkill -x brain`).
- **Always launch detached** (`setsid -f ... >/dev/null 2>&1 </dev/null`) so the desktop window stays open after the command exits.
- Documentation-only changes (such as `README.md`, `AGENTS.md`, `CHANGELOG.md`, `docs/`) do not require rebuilding, reinstalling, or restarting the client unless explicitly requested.

## Auto Commits

- Commit after every completed task without waiting to be asked.
- Commit only the files that belong to that task; leave unrelated work and scratch files alone.
- Write a concise commit message describing the task, and do not push unless asked.

## Project Conventions

- Follow the guidelines in `CONTRIBUTING.md`: keep changes focused, keep `cargo fmt`, `cargo clippy --all-targets`, and `cargo test --locked` clean.
- Palette and typography live in `src/theme.rs` with semantic colour names; preserve the intentional visual language (square corners, Geist Pixel typography, restrained accent colour).
