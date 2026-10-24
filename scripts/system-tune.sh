#!/usr/bin/env bash
# Ottimizzazioni di sistema per inferenza LLM su Yoga Slim 7 (Core Ultra 7 155H, 32 GB, Arc iGPU).
# Uso:  sudo scripts/system-tune.sh apply     # applica (non persistente, tranne memlock)
#       sudo scripts/system-tune.sh persist   # rende persistenti sysctl + memlock
#       sudo scripts/system-tune.sh revert    # torna ai default
#            scripts/system-tune.sh status    # mostra stato attuale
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
  # Profilo performance: alza i limiti di potenza (PL1/PL2) e l'EPP -> più token/s.
  powerprofilesctl set performance 2>/dev/null || echo performance > /sys/firmware/acpi/platform_profile
  for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    echo performance > "$f" 2>/dev/null || true
  done
  # Il modello (13-20 GB) deve restare in RAM: evita che venga swappato.
  sysctl -q vm.swappiness=10
  # Meno latenza nel riscrivere pagine sporche durante i download dei modelli.
  sysctl -q vm.dirty_background_ratio=5 vm.dirty_ratio=10
  # THP su madvise: llama.cpp usa mmap, madvise è il compromesso corretto.
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
  # i915: il watchdog (heartbeat 2.5s / preempt 7.5s) resetta la GPU durante i dispatch
  # Vulkan lunghi dei MoE -> "vk::Queue::submit: ErrorDeviceLost". Allunghiamo i timeout.
  for e in /sys/class/drm/card*/engine/{rcs0,ccs0}; do
    [ -d "$e" ] || continue
    echo 60000 > "$e/preempt_timeout_ms"
    echo 20000 > "$e/heartbeat_interval_ms"
  done
  echo "applicato"
}

persist() {
  cat > "$SYSCTL_FILE" <<EOF
vm.swappiness=10
vm.dirty_background_ratio=5
vm.dirty_ratio=10
EOF
  # Permette --mlock in llama.cpp (blocca i pesi in RAM).
  cat > "$LIMITS_FILE" <<EOF
$USER_NAME soft memlock unlimited
$USER_NAME hard memlock unlimited
EOF
  sysctl -q -p "$SYSCTL_FILE"
  echo "persistito ($SYSCTL_FILE, $LIMITS_FILE) - memlock attivo dal prossimo login"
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
  echo "ripristinato"
}

case "${1:-status}" in
  apply) apply; status ;;
  persist) persist ;;
  revert) revert; status ;;
  status) status ;;
  *) echo "uso: $0 apply|persist|revert|status"; exit 1 ;;
esac
