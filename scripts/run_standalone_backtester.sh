#!/bin/zsh
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"

cargo build --release -p tr-strategy --bin standalone_backtester

label="com.bybit.strategy-lab.backtester"
launch_agent_dir="$HOME/Library/LaunchAgents"
launch_agent="$launch_agent_dir/$label.plist"
mkdir -p "$launch_agent_dir"
cp "$project_dir/scripts/$label.plist" "$launch_agent"
uid="$(id -u)"
launchctl bootout "gui/$uid/$label" 2>/dev/null || true
sleep 1
launchctl bootstrap "gui/$uid" "$launch_agent"
launchctl kickstart -k "gui/$uid/$label"
echo "Backtester / Strategy Finder: http://localhost:8788/"
