#!/usr/bin/env bash
# Symlink the shortify skill into every agent that reads SKILL.md folders.
# Usage: ./install.sh [--copy]   (default: symlink, so edits here apply everywhere)
set -euo pipefail

src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/skills/shortify"
mode="link"
[[ "${1:-}" == "--copy" ]] && mode=copy

targets=(
	"$HOME/.claude/skills"          # Claude Code (OpenCode also reads this)
	"$HOME/.codex/skills"           # Codex
	"$HOME/.agents/skills"          # Codex / generic agent-skills location
	"$HOME/.config/opencode/skills" # OpenCode
)

for dir in "${targets[@]}"; do
	[[ -d "$dir" ]] || continue
	dest="$dir/shortify"
	if [[ -e "$dest" && ! -L "$dest" ]]; then
		echo "skip $dest (exists and is not a symlink)"
		continue
	fi
	rm -f "$dest"
	if [[ $mode == copy ]]; then cp -R "$src" "$dest"; else ln -s "$src" "$dest"; fi
	echo "installed $dest"
done
