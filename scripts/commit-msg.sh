#!/bin/sh
# Conventional commits: `type(scope): Capitalized summary`.
msg=$(head -1 "$1")
if ! printf '%s' "$msg" | grep -qE '^[a-z]+\([a-z0-9_-]+\): [A-Z]'; then
  # CI passes pull request titles here. `echo` would turn a literal `\n` in one
  # into a line break, and a line starting with `::error::` is a command to
  # GitHub Actions.
  printf "commit-msg: expected 'type(scope): Capitalized summary', got: %s\n" "$msg" >&2
  exit 1
fi
