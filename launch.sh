#!/usr/bin/env bash
set -euo pipefail

# Bash version of launch.fish with Ctrl-C cleanup.
# Launches: foxglove bridge, looping bag, truncate_zone.py, fake_gaze.py, tentacules.py

PIDS=()

cleanup() {
  echo "\n[*] Caught signal; stopping background processes..."
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait || true
  exit 130
}
trap cleanup INT TERM

echo "[+] Starting Foxglove bridge..."
ros2 launch foxglove_bridge foxglove_bridge_launch.xml &
PIDS+=("$!")

echo "[+] Playing bag (looping)..."
ros2 bag play bags/sy27_normal/sy27_normal_0.mcap --loop &
PIDS+=("$!")

echo "[+] Starting truncate_zone.py..."
python3 ws/src/preprocessing/preprocessing/truncate_zone.py &
PIDS+=("$!")

echo "[+] Starting tentacules.py..."
python3 ws/src/navigation_p/navigation_p/tentacules.py &
PIDS+=("$!")

echo "[+] Starting fake_gaze.py..."
python3 ws/src/navigation_p/navigation_p/fake_gaze.py
echo "\n[✓] All processes started. Press Ctrl-C to stop."
wait
