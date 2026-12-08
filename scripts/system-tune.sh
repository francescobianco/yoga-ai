#!/usr/bin/env bash
# System tuning for LLM inference on the Yoga Slim 7 (Core Ultra 7 155H, 32 GB, Arc iGPU).
# Usage: sudo scripts/system-tune.sh apply     # apply (not persistent, except memlock)
#        sudo scripts/system-tune.sh persist   # make sysctl + memlock persistent
#        sudo scripts/system-tune.sh revert    # back to defaults
#             scripts/system-tune.sh status    # show the current state
set -euo pipefail

USER_NAME="${SUDO_USER:-$USER}"
SYSCTL_FILE=/etc/sysctl.d/90-yoga-ai.conf
LIMITS_FILE=/etc/security/limits.d/90-yoga-ai.conf

status() {
  echo "power profile : $(powerprofilesctl get 2>/dev/null || cat /sys/firmware/acpi/platform_profile)"
  echo "governor      : $(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
  echo "EPP           : $(sort -u /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference | tr '\n' ' ')"
  echo "THP           : $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
  echo "swappiness    : $(sysctl -n vm.swappiness)"
  echo "memlock (user): $(ulimit -l)"
  echo "AC online     : $(cat /sys/class/power_supply/AC*/online 2>/dev/null || echo '?')"
  for e in /sys/class/drm/card*/engine/{rcs0,ccs0}; do
    [ -d "$e" ] && echo "gpu $(basename "$e")      : preempt=$(cat "$e/preempt_timeout_ms")ms heartbeat=$(cat "$e/heartbeat_interval_ms")ms"
  done
}

apply() {
  # Performance profile: raises the power limits (PL1/PL2) and the EPP -> more tokens/s.
  powerprofilesctl set performance 2>/dev/null || echo performance > /sys/firmware/acpi/platform_profile
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    echo performance > "$f" 2>/dev/null || true
  done
  # The model (13-20 GB) must stay in RAM: keep it from being swapped out.
  sysctl -q vm.swappiness=10
  # Less latency writing back dirty pages while downloading models.
  sysctl -q vm.dirty_background_ratio=5 vm.dirty_ratio=10
  # THP on madvise: llama.cpp uses mmap, madvise is the right compromise.
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
  # i915: the watchdog (heartbeat 2.5s / preempt 7.5s) resets the GPU during long Vulkan
  # dispatches of MoE models -> "vk::Queue::submit: ErrorDeviceLost". Lengthen the timeouts.
  for e in /sys/class/drm/card*/engine/{rcs0,ccs0}; do
    [ -d "$e" ] || continue
    echo 60000 > "$e/preempt_timeout_ms"
    echo 20000 > "$e/heartbeat_interval_ms"
  done
  echo "applied"
}

persist() {
  cat > "$SYSCTL_FILE" <<EOF
vm.swappiness=10
vm.dirty_background_ratio=5
vm.dirty_ratio=10
EOF
  # Allows --mlock in llama.cpp (locks the weights in RAM).
  cat > "$LIMITS_FILE" <<EOF
$USER_NAME soft memlock unlimited
$USER_NAME hard memlock unlimited
EOF
  sysctl -q -p "$SYSCTL_FILE"
  echo "persisted ($SYSCTL_FILE, $LIMITS_FILE) - memlock active from the next login"
}

revert() {
  rm -f "$SYSCTL_FILE" "$LIMITS_FILE"
  powerprofilesctl set balanced 2>/dev/null || echo balanced > /sys/firmware/acpi/platform_profile
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    echo balance_performance > "$f" 2>/dev/null || true
  done
  sysctl -q vm.swappiness=60 vm.dirty_background_ratio=10 vm.dirty_ratio=20
  for e in /sys/class/drm/card*/engine/{rcs0,ccs0}; do
    [ -d "$e" ] || continue
    echo 7500 > "$e/preempt_timeout_ms"; echo 2500 > "$e/heartbeat_interval_ms"
  done
  echo "reverted"
}

case "${1:-status}" in
  apply) apply; status ;;
  persist) persist ;;
  revert) revert; status ;;
  status) status ;;
  *) echo "usage: $0 apply|persist|revert|status"; exit 1 ;;
esac
