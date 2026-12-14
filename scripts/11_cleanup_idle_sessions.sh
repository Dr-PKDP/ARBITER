#!/usr/bin/env bash
# Lists tmux sessions named arbiter_* and, with --kill, ends only the IDLE ones. A session is busy if its shell has a child
# process (a running script, server or sweep). Sessions with any other name are never touched; pkill is never used.
# Usage: bash 11_cleanup_idle_sessions.sh [--kill] [--keep=name1,name2]
set -uo pipefail
KILL=0; KEEP=""
for a in "$@"; do case "$a" in --kill) KILL=1;; --keep=*) KEEP="${a#--keep=}";; esac; done
for s in $(tmux ls -F '#S' 2>/dev/null | grep '^arbiter_'); do
  case ",$KEEP," in *",$s,"*) echo "keep   $s (requested)"; continue;; esac
  busy=0
  for pid in $(tmux list-panes -t "$s" -F '#{pane_pid}'); do pgrep -P "$pid" >/dev/null 2>&1 && busy=1; done
  if [ "$busy" = 1 ]; then echo "BUSY   $s (left alone)"
  elif [ "$KILL" = 1 ]; then tmux kill-session -t "$s" && echo "killed $s"
  else echo "idle   $s (would kill; rerun with --kill)"; fi
done
