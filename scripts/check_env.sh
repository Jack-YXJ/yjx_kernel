#!/usr/bin/env bash
# 中文资源检查：创建并清理一个临时写入文件；其他操作只读。
# 不运行模型或 GPU 实验，不预约 GPU，不修改实验配置。
set -uo pipefail
ROOT=/data/weiruiyang2024/yjx_kernel
MIN_GPU=""
MIN_DISK=""
ROOT_SET=0
FAIL=0
PROBE=""

usage() {
  cat <<'HELP'
用法：
  bash check_env.sh
  bash check_env.sh [检查目录] [--gpu-mem-gib 数值] [--disk-gib 数值]
示例：
  bash check_env.sh --gpu-mem-gib 12 --disk-gib 20
需求单位均为 GiB。不填写需求时只列资源快照与可申请候选。
退出码 0：检查完成且有候选，满足已填写需求；不保证实验能成功。
退出码 1：检查失败、需求不满足或没有候选；2：参数错误。
HELP
}
number() { [[ "$1" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)$ ]]; }
trim() {
  local v="$1"
  v="${v#"${v%%[![:space:]]*}"}"
  v="${v%"${v##*[![:space:]]}"}"
  printf '%s' "$v"
}
human_bytes() {
  awk -v n="$1" 'BEGIN {
    if(n>=1099511627776) printf "%.2f TiB",n/1099511627776;
    else printf "%.2f GiB",n/1073741824;
  }'
}
human_mib() { awk -v n="$1" 'BEGIN {printf "%.2f GiB (%s MiB)",n/1024,n}'; }
cleanup() {
  if [[ -n "$PROBE" && -f "$PROBE" ]]; then rm -f -- "$PROBE"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --gpu-mem-gib|--disk-gib)
      opt="$1"
      if (($#<2)) || ! number "$2"; then
        printf '参数错误：%s 后面需要非负数。\n' "$opt" >&2; exit 2
      fi
      if [[ "$opt" == --gpu-mem-gib ]]; then MIN_GPU="$2"; else MIN_DISK="$2"; fi
      shift 2 ;;
    --*) printf '未知选项：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    *)
      if ((ROOT_SET)); then printf '只能指定一个检查目录。\n' >&2; exit 2; fi
      ROOT="$1"; ROOT_SET=1; shift ;;
  esac
done

printf '服务器资源检查 | %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf '目录：%s\n单位：1 GiB = 1024 MiB；1 TiB = 1024 GiB。\n' "$ROOT"
printf '本次只作快照，不占卡、不启动实验。\n'

printf '\n【1 / 4】目录与磁盘\n'
if [[ ! -d "$ROOT" ]]; then printf '目录不存在，请先确认路径。\n' >&2; exit 1; fi
if PROBE=$(mktemp "$ROOT/.check_env.XXXXXXXX" 2>/dev/null); then
  if printf 'environment check\n' > "$PROBE"; then
    printf '目录写入：正常（临时测试文件已安排清理）。\n'
  else
    printf '目录写入：失败，无法正常保存实验产物。\n'; FAIL=1
  fi
  cleanup; PROBE=""
else
  printf '目录写入：失败，请检查权限、配额或空间。\n'; FAIL=1
fi
if DISK_INFO=$(LC_ALL=C df -PB1 -- "$ROOT" 2>/dev/null); then
  read -r dt du dfree dp < <(printf '%s\n' "$DISK_INFO" | awk 'NR==2 {print $2,$3,$4,$5}')
  if number "${dt:-}" && number "${du:-}" && number "${dfree:-}"; then
    printf '所在分区：%s\n' "$(printf '%s\n' "$DISK_INFO" | awk 'NR==2 {print $NF}')"
    printf '  总容量：%s\n  已使用：%s（分区使用率 %s）\n  可使用：%s\n' \
      "$(human_bytes "$dt")" "$(human_bytes "$du")" "$dp" "$(human_bytes "$dfree")"
    printf '  这是共享分区容量，未检查个人配额；总量与已用/可用之差含保留空间。\n'
    if [[ -n "$MIN_DISK" ]]; then
      if awk -v f="$dfree" -v n="$MIN_DISK" 'BEGIN {exit !(f<n*1073741824)}'; then
        printf '  需求至少 %s GiB：空间不足。\n' "$MIN_DISK"; FAIL=1
      else
        printf '  需求至少 %s GiB：分区可用空间满足。\n' "$MIN_DISK"
      fi
    else
      printf '  还未填写实验磁盘需求，可用 --disk-gib 指定。\n'
    fi
  else
    printf '磁盘信息格式异常，无法判断余量。\n'; FAIL=1
  fi
else
  printf '磁盘信息读取失败。\n'; FAIL=1
fi

printf '\n【2 / 4】服务器内存与当前终端工具\n'
if [[ -r /proc/meminfo ]]; then
  read -r ram_total ram_free < <(
    awk '/^MemTotal:/ {t=$2*1024} /^MemAvailable:/ {a=$2*1024}
         END {printf "%.0f %.0f\n",t,a}' /proc/meminfo
  )
  printf 'CPU 内存 RAM：总共 %s / 可供程序使用约 %s。\n' \
    "$(human_bytes "$ram_total")" "$(human_bytes "$ram_free")"
  printf 'RAM 和 GPU 显存是两种资源。\n'
fi
if command -v git >/dev/null 2>&1; then
  printf 'Git：%s\n' "$(git --version)"
else
  printf 'Git：未找到。\n'; FAIL=1
fi
if command -v python3 >/dev/null 2>&1; then
  printf '当前 Python：%s | %s\n' "$(python3 -V 2>&1)" "$(command -v python3)"
  printf '  只显示当前终端的 Python；未验证项目虚拟环境、PyTorch 或 Triton。\n'
else
  printf '当前 Python：未找到 python3。\n'; FAIL=1
fi

printf '\n【3 / 4】每张 GPU 的显存与占用\n'
if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf '未找到 nvidia-smi，无法检查 GPU。\n'; exit 1
fi
if ! command -v timeout >/dev/null 2>&1; then
  printf '缺少 timeout，未发起可能长时间无响应的驱动查询。\n'; exit 1
fi
if ! GPU_INFO=$(timeout 10s nvidia-smi \
  --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader,nounits 2>&1); then
  printf 'GPU 查询失败或超过 10 秒：\n%s\n' "$GPU_INFO"; exit 1
fi
APPS_KNOWN=1
if ! APP_INFO=$(timeout 10s nvidia-smi \
  --query-compute-apps=gpu_uuid,pid,used_gpu_memory,process_name \
  --format=csv,noheader,nounits 2>&1); then
  APPS_KNOWN=0; APP_ERROR="$APP_INFO"; APP_INFO=""; FAIL=1
fi
declare -A COUNTS=()
declare -A DETAILS=()
while IFS=, read -r au ap am an; do
  au=$(trim "${au:-}"); ap=$(trim "${ap:-}")
  [[ -n "$au" && "$ap" =~ ^[0-9]+$ ]] || continue
  am=$(trim "${am:-}"); an=$(trim "${an:-}")
  owner=$(ps -o user= -p "$ap" 2>/dev/null || true); owner=$(trim "$owner")
  [[ -n "$owner" ]] || owner="已退出或用户不可见"
  if number "$am"; then mem=$(human_mib "$am"); else mem="驱动未报告"; fi
  COUNTS["$au"]=$(( ${COUNTS["$au"]:-0} + 1 ))
  DETAILS["$au"]="${DETAILS["$au"]:-}    用户 $owner | PID $ap | 显存 $mem | ${an##*/}"$'\n'
done <<< "$APP_INFO"

CANDIDATES=()
GPU_COUNT=0
while IFS=, read -r gi gu gn gt gm gf gz; do
  gi=$(trim "${gi:-}"); gu=$(trim "${gu:-}"); gn=$(trim "${gn:-}")
  gt=$(trim "${gt:-}"); gm=$(trim "${gm:-}"); gf=$(trim "${gf:-}"); gz=$(trim "${gz:-}")
  [[ -n "$gi" ]] || continue
  GPU_COUNT=$((GPU_COUNT+1))
  printf '\nGPU %s — %s\n' "$gi" "$gn"
  if ! number "$gt" || ! number "$gm" || ! number "$gf"; then
    printf '  显存数据不完整，暂不列为候选。\n'; FAIL=1; continue
  fi
  printf '  总显存：%s\n  已占用：%s\n  可使用：%s\n' \
    "$(human_mib "$gt")" "$(human_mib "$gm")" "$(human_mib "$gf")"
  reserve=$(awk -v t="$gt" -v u="$gm" -v f="$gf" 'BEGIN {printf "%.0f",t-u-f}')
  if [[ "$reserve" =~ ^[0-9]+$ ]] && ((reserve>0)); then
    printf '  其余差额约 %s，含驱动保留等；可用量以驱动报告为准。\n' "$(human_mib "$reserve")"
  fi
  if number "$gz"; then
    printf '  计算利用率：%s%%（瞬时读数；0%% 不等于没人占卡）。\n' "$gz"
  else
    printf '  计算利用率：未知。\n'
  fi
  count=${COUNTS["$gu"]:-0}
  if ((APPS_KNOWN==0)); then
    printf '  进程读取失败，不能确认占用；暂不列为候选。\n'
  elif ((count>0)); then
    printf '  检测到 %s 个计算进程：\n%s' "$count" "${DETAILS["$gu"]}"
    printf '  建议：已有计算进程，先不要在此启动性能实验。\n'
  elif ! number "$gz"; then
    printf '  未见计算进程，但利用率未知，暂不列为候选。\n'
  elif awk -v u="$gz" 'BEGIN {exit !(u>0)}'; then
    printf '  未见计算进程，但有计算活动，暂不列为候选。\n'
  elif [[ -n "$MIN_GPU" ]] && awk -v f="$gf" -v n="$MIN_GPU" 'BEGIN {exit !(f<n*1024)}'; then
    printf '  未见计算进程，但剩余显存不足需求 %s GiB。\n' "$MIN_GPU"
  else
    CANDIDATES+=("$gi")
    if [[ -n "$MIN_GPU" ]]; then
      printf '  建议：可申请候选；未见计算进程，剩余显存满足 %s GiB。\n' "$MIN_GPU"
    else
      printf '  建议：可申请候选；未见计算进程，实验显存需求尚未填写。\n'
    fi
  fi
done <<< "$GPU_INFO"
if ((APPS_KNOWN==0)); then printf '\n进程查询错误：%s\n' "$APP_ERROR"; fi
if ((GPU_COUNT==0)); then printf '未读到任何 GPU。\n'; FAIL=1; fi

printf '\n【4 / 4】下一步怎么选\n'
if ((${#CANDIDATES[@]})); then
  printf '本次可申请的 GPU 编号：%s\n' "${CANDIDATES[*]}"
  printf '它们只是当前快照中的候选；启动前仍需确认没有队友预留。\n'
else
  printf '没有找到可申请候选，请看每张卡的具体原因。\n'; FAIL=1
fi
if [[ -z "$MIN_GPU" ]]; then
  printf '未填写实验显存需求，因此不能承诺某张卡一定跑得下。\n'
fi
printf '本检查不验证新基线入口、CUDA/PyTorch/Triton 兼容性或 profiling。\n'
printf '不再显示旧框架的暂停标记、模糊进程计数和锁文件列表；这些不是资源余量。\n'
if ((FAIL)); then
  printf '结论：有需要处理的项目（退出码 1），请看上面的失败、需求或占用说明。\n'
else
  printf '结论：基础检查完成（退出码 0），不等于实验已经通过验收。\n'
fi
exit "$FAIL"

