# Security

`brain` is a window on your own machine. It talks to the local server, reads the state of
the machine and writes a small config file of its own. It opens no ports of its own and
sends nothing anywhere.

## Reporting a problem

If you find something that looks wrong - a path it should not read, a file it should not
write, or a way to make it do something it should not - please open an issue with what you
did and what happened, and mark it as a security issue so it stays private until it is
fixed.

You can also write to the author directly: mdrezav@gmail.com.

## What it touches

| what | where |
|---|---|
| its own settings | `~/.config/brain/config.toml` |
| the server's log | the log file named in the config |
| the machine | `nvidia-smi`, `free`, the model files, the adapter files |
| the server | `http://127.0.0.1:8080/` |

Nothing is written outside your home directory, and nothing leaves the machine.
