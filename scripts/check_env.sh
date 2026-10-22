#!/usr/bin/env bash
# 目录与写入自检；只读检查 + 一个临时探针，不改任何已有文件。
# 用法: bash check_env.sh [目录]
set -uo pipefail

ROOT="${1:-/data/weiruiyang2024/yjx_kernel}"
fail=0

say() { printf '%-24s %s\n' "$1" "$2"; }

echo "=== 目录与写入 ==="
if [ -d "$ROOT" ]; then say "dir_exists" "OK  $ROOT"; else say "dir_exists" "FAIL"; fail=1; fi
say "owner" "$(stat -c '%U:%G %a' "$ROOT" 2>/dev/null || echo unknown)"

probe="$ROOT/.write_probe.$$"
if printf 'probe %s\n' "$(date -Is)" > "$probe" 2>/dev/null && [ -s "$probe" ]; then
  say "write_probe" "OK"
else
  say "write_probe" "FAIL"; fail=1
fi
rm -f "$probe"

p="$ROOT/.perm_probe.$$"
if touch "$p" 2>/dev/null && chmod 600 "$p" 2>/dev/null; then
  mode=$(stat -c '%a' "$p")
  if [ "$mode" = "600" ]; then say "chmod_600" "OK"; else say "chmod_600" "FAIL ($mode)"; fail=1; fi
else
  say "chmod_600" "FAIL"; fail=1
fi
rm -f "$p"

echo
echo "=== 磁盘与工具链 ==="
say "disk" "$(df -h "$ROOT" | awk 'NR==2{print $2" total, "$4" avail ("$5" used)"}')"
say "git" "$(git --version 2>/dev/null || echo missing)"
say "python3" "$(python3 -V 2>&1 || echo missing)"
say "nvidia-smi" "$(command -v nvidia-smi >/dev/null && echo present || echo missing)"

echo
echo "=== GPU 快照（只读） ==="
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader,nounits
  echo "--- compute apps ---"
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
  if [ -z "$apps" ]; then echo "(none)"; else echo "$apps"; fi
else
  echo "nvidia-smi missing"
fi

echo
echo "=== 实验框架状态（只读） ==="
SM=/data/weiruiyang2024/starmind
if [ -d "$SM" ]; then
  if [ -f "$SM/runs/EXPERIMENTS_PAUSED.json" ]; then
    say "paused_marker" "PRESENT (新工作会被阻止)"
  else
    say "paused_marker" "absent"
  fi
  say "running_procs" "$(pgrep -af 'experiment\.py|atrex|optimize\.py' 2>/dev/null | grep -v grep | wc -l) 个"
  say "gpu_locks" "$(ls "$SM/.cache/gpu-locks" 2>/dev/null | tr '\n' ' ')"
else
  say "starmind" "missing"
fi

echo
if [ "$fail" -eq 0 ]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
exit "$fail"
