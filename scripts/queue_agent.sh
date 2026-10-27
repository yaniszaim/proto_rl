#!/bin/bash
# Run the experiment queue (scripts/experiment_queue.py) as a login agent: it starts at login, restarts if it crashes, keeps the
# Mac awake while it runs (caffeinate), and pauses jobs on battery. Remove it at any time with: uninstall.
#
#   bash scripts/queue_agent.sh install     install and start
#   bash scripts/queue_agent.sh uninstall   stop and remove (finished results are kept)
#   bash scripts/queue_agent.sh status      is it loaded?
#
# Closing the lid: macOS sleeps on lid close even when caffeinate is running, which suspends (does not kill) the
# runs until the lid opens. To keep running with the lid closed (plugged in), run once:  sudo pmset -a disablesleep 1
# and to restore normal sleep later:                                                  sudo pmset -a disablesleep 0
set -euo pipefail
LABEL=com.yaniszaim.protorl.queue
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PY=/opt/anaconda3/bin/python
case "${1:-status}" in
  install)
    mkdir -p "$REPO/results/queue" "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/caffeinate</string><string>-is</string>
    <string>$PY</string><string>$REPO/scripts/experiment_queue.py</string><string>run</string>
  </array>
  <key>WorkingDirectory</key><string>$REPO</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>60</integer>
  <key>Nice</key><integer>5</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$REPO/results/queue/runner.out</string>
  <key>StandardErrorPath</key><string>$REPO/results/queue/runner.err</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>/opt/anaconda3/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>PYTHONUNBUFFERED</key><string>1</string>
  </dict>
</dict>
</plist>
PL
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$PLIST"
    echo "installed and started: $PLIST"
    ;;
  uninstall)
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "stopped and removed (results and queue state are kept)"
    ;;
  status)
    if launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
      launchctl print "gui/$(id -u)/$LABEL" | grep -E "state =|pid =|last exit" | sed 's/^[[:space:]]*/  /'
    else
      echo "not installed"
    fi
    ;;
  *) echo "usage: bash scripts/queue_agent.sh install|uninstall|status"; exit 1 ;;
esac
