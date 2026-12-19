#!/usr/bin/env python3
"""KB250 Unattended 2-Week Telegram Push Reporter (PUSH-ONLY, zero getUpdates conflict).

Reads credentials strictly from 0600 file:
  /data/weiruiyang2024/starmind_hardgate_v3_probe/.tools/pi-state/tg_bot.json
Uses local proxy (http://127.0.0.1:7890 / socks5h://127.0.0.1:7891) with direct fallback.

Notification Policy (High-Signal, Anti-Spam):
  1) Startup card: immediately confirms campaign + proxy + GPU status on launch.
  2) GPU lease events: notifies immediately when a worker claims/releases a persistent A30 card.
  3) Early verification (first 6 completed jobs): pushes individual job report so user verifies
     L1/L2/L3 strict pass, speedup, v2.3 throttle, and online card admission right away.
  4) Milestone & Periodic Digest: after job #6, pushes a structured Arm x Level scorecard +
     recent highlights every 15 completed jobs (1 full Wave) OR every 4 hours, attaching
     `KB250_PROGRESS_SUMMARY.md` as a document.
  5) Instant Anomaly / Completion Alerts: bridge 18724 unhealthy, all tiers cooling, cost fuse
     triggered, supervisor crashed, or campaign 100% finished.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request
from typing import Any

V3_PROBE = Path(os.environ.get("STARMIND_V3_PROBE", "/data/weiruiyang2024/starmind_hardgate_v3_probe"))
OUT_DIR = V3_PROBE / "audits/kb250_20261211"
MANIFEST = OUT_DIR / "kb250_campaign_manifest.json"
SUP_STATE = OUT_DIR / "kb250_supervisor_state.json"
SUMMARY_MD = OUT_DIR / "KB250_PROGRESS_SUMMARY.md"
STATE_FILE = OUT_DIR / "tg_kb250_reporter_state.json"
CFG_FILE = V3_PROBE / ".tools/pi-state/tg_bot.json"
BRIDGE_HEALTH_URL = "http://127.0.0.1:18724/health"
DEFAULT_PROXY = "http://127.0.0.1:7890"


def now_cn() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S +0800")


def read_json(p: Path) -> dict[str, Any]:
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_json(p: Path, obj: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def tg_call(token: str, method: str, payload: dict[str, Any], proxy: str | None = DEFAULT_PROXY, timeout: float = 25.0) -> dict[str, Any]:
    url = f"https://api.telegram.org/bot{token}/{method}"
    data_str = json.dumps(payload, ensure_ascii=False)
    seen: list[str | None] = []
    for p in (proxy, "socks5h://127.0.0.1:7891", "http://127.0.0.1:7890", None):
        if p not in seen:
            seen.append(p)
    errs: list[str] = []
    for retry_idx, backoff_s in enumerate((0.0, 2.0, 6.0)):
        if backoff_s > 0:
            time.sleep(backoff_s)
        for prx in seen:
            cmd = ["curl", "-sS", "--max-time", str(int(timeout)), "-X", "POST", "-H", "Content-Type: application/json", "-d", "@-"]
            if prx:
                cmd += ["-x", prx]
            cmd.append(url)
            try:
                proc = subprocess.run(cmd, input=data_str, text=True, capture_output=True, timeout=timeout + 5)
                if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
                    res = json.loads(proc.stdout)
                    if res.get("ok"):
                        return res
                    errs.append(f"r{retry_idx}:{prx}: {proc.stdout[:180]}")
                else:
                    errs.append(f"r{retry_idx}:{prx}: rc={proc.returncode} {proc.stderr[:140]}")
            except Exception as exc:
                errs.append(f"r{retry_idx}:{prx}: {str(exc)[:140]}")
    safe_err = " | ".join(errs[-6:]).replace(token, "<REDACTED>")
    raise RuntimeError(f"Telegram {method} failed: {safe_err}")


def is_hw_oom_excluded_rec(rec: dict[str, Any]) -> bool:
    note = str(rec.get("error_note") or "")
    stop = str(((rec.get("audit") or {}).get("starmind_result") or {}).get("stop_reason") or "")
    return ("a30_24gb_hw_oom" in note) or (stop == "a30_24gb_hw_oom")


def tg_send_text(token: str, chat_id: int, text: str, proxy: str | None = DEFAULT_PROXY) -> None:
    limit = 3800
    parts: list[str] = []
    if len(text) <= limit:
        parts = [text]
    else:
        cur: list[str] = []
        clen = 0
        for ln in text.splitlines(keepends=True):
            if clen + len(ln) > limit and cur:
                parts.append("".join(cur).rstrip())
                cur, clen = [], 0
            cur.append(ln)
            clen += len(ln)
        if cur:
            parts.append("".join(cur).rstrip())
    for part in parts:
        payload = {"chat_id": chat_id, "text": part, "parse_mode": "HTML", "disable_web_page_preview": True}
        try:
            res = tg_call(token, "sendMessage", payload, proxy=proxy)
        except Exception:
            payload.pop("parse_mode", None)
            res = tg_call(token, "sendMessage", payload, proxy=proxy)
        mid = (res.get("result") or {}).get("message_id")
        print(f"[tg_kb250] sendMessage OK message_id={mid} len={len(part)} at {now_cn()}", flush=True)


def tg_send_document(token: str, chat_id: int, file_path: Path, caption: str = "", proxy: str | None = DEFAULT_PROXY) -> None:
    if not file_path.is_file():
        return
    url = f"https://api.telegram.org/bot{token}/sendDocument"
    seen: list[str | None] = []
    for p in (proxy, "socks5h://127.0.0.1:7891", "http://127.0.0.1:7890", None):
        if p not in seen:
            seen.append(p)
    for prx in seen:
        cmd = ["curl", "-sS", "--max-time", "45", "-F", f"chat_id={chat_id}", "-F", f"document=@{file_path}"]
        if caption:
            cmd += ["-F", f"caption={caption[:950]}"]
        if prx:
            cmd += ["-x", prx]
        cmd.append(url)
        try:
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=50)
            if proc.returncode == 0 and '"ok":true' in proc.stdout:
                return
        except Exception:
            pass


def check_bridge_health() -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(BRIDGE_HEALTH_URL, timeout=6) as r:
            h = json.loads(r.read().decode("utf-8"))
        tiers = h.get("failover_tiers") or []
        healthy = [t["name"] for t in tiers if t.get("healthy")]
        summary = ", ".join(
            f"{t['name']}({'OK' if t.get('healthy') else 'CD'}|req={t.get('stats', {}).get('completed', 0)})"
            for t in tiers
        )
        return (len(healthy) > 0), summary
    except Exception as exc:
        return False, f"UNREACHABLE ({type(exc).__name__})"


def query_gpus_short() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        return " | ".join(f"G{ln.strip().replace(', ', ':')}" for ln in out.splitlines() if ln.strip())
    except Exception:
        return "nvidia-smi unavailable"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def format_single_job_card(jid: str, rec: dict[str, Any], manifest: dict[str, Any], state: dict[str, Any]) -> str:
    aud = rec.get("audit") or {}
    sr = aud.get("starmind_result") or {}
    uf = aud.get("universal_final_stripped") or {}
    eu = rec.get("experience_usage") or {}
    evo = rec.get("online_evolution") or {}

    strict = bool(uf.get("all_pass")) if uf else False
    sp = uf.get("speedup_eager")
    sp_s = f"{float(sp):.3f}x" if isinstance(sp, (int, float)) else "-"
    tok = int(aud.get("starmind_tokens") or 0) / 1e6
    prom = int(sr.get("promotions") or 0)
    dyn = int(eu.get("v23_dynamic_inject_calls") or 0)
    thr = int(eu.get("v23_throttled_calls") or 0)
    adm = int(evo.get("admitted_count") or 0)
    done_n = len(manifest.get("jobs") or {})
    tot_n = int(manifest.get("total_planned_jobs") or 1000)
    sp_obj = state.get("spend") or {}
    spend = float(sp_obj.get("estimated_usd") or 0.0)
    ok_usd = float(sp_obj.get("openkodo_usd") or 0.0)
    ok_pct = float(sp_obj.get("openkodo_pct") or 0.0)
    oc_usd = float(sp_obj.get("opencode_go_usd") or 0.0)
    oc_pct = float(sp_obj.get("opencode_go_pct") or 0.0)
    icon = "✅" if strict else ("⚠️" if prom > 0 else "❌")

    # Same-task cross-arm peer comparison
    tid = str(rec.get("task_id") or "")
    jobs_map = manifest.get("jobs") or {}
    proto = str(manifest.get("protocol") or "v23_legacy")
    peer_arms = (
        ("WIKI_STATIC", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25", "EXP_OFF")
        if proto == "v26_kb100_1214"
        else (("WIKI_STATIC", "WIKI_PLUS_EVO", "EXP_OFF") if proto == "v24_clean" else ("EXP_OFF", "HUMAN_WIKI", "V23_HYBRID", "V23_SELF_EVO"))
    )
    peers: list[str] = []
    for pa in peer_arms:
        prec = jobs_map.get(f"{tid}__{pa}")
        if not prec:
            continue
        puf = (prec.get("audit") or {}).get("universal_final_stripped") or {}
        psp = puf.get("speedup_eager")
        pok = bool(prec.get("strict_correct", puf.get("all_pass"))) if (puf or "strict_correct" in prec) else False
        ps = f"{float(psp):.3f}x" if (pok and isinstance(psp, (int, float))) else ("PASS" if pok else "FAIL")
        peers.append(f"{pa}={ps}")

    fast102 = bool(rec.get("fast_102", False))
    inv = bool(rec.get("infra_invalid", False))
    rr = rec.get("route_receipt") or {}
    evo_used = len(rr.get("selected_from_evo") or [])
    clk = (uf.get("gpu_clock") or {})
    sm_mhz = clk.get("sm_mhz") or clk.get("sm_clk_mhz") or "-"
    spend_s = f"${spend:.2f} (OpenKodo ~${ok_usd:.2f} | OpenCodeGo ${oc_usd:.2f})"
    lines = [
        f"{icon} <b>KB250 ({html.escape(proto)}) #{done_n}/{tot_n}</b>: <code>{html.escape(jid)}</code>",
        f"• Wave {rec.get('wave', '-')} | <b>{rec.get('level')}</b>/{html.escape(str(rec.get('primary_family') or '-'))} / <code>{rec.get('arm')}</code> | GPU {rec.get('gpu_index')} ({sm_mhz} MHz) | {rec.get('elapsed_s')}s",
        f"• StrictCorrect: <b>{rec.get('strict_correct', strict)}</b> | Fast(>1.02x): <b>{fast102}</b> | Speedup: <b>{sp_s}</b> | Inv: {inv} | Tok: {tok:.2f}M",
        f"• 经验行为: list/load={eu.get('list_notes_calls', 0)}/{eu.get('load_notes_calls', 0)} | Evo卡命中={evo_used} | 动态注入={dyn} | 新收卡=+{adm}",
        f"• 同题对比 ({html.escape(tid)}): <code>{html.escape(' | '.join(peers))}</code>",
        f"• 本轮校准花费: <b>{spend_s}</b>",
    ]
    return "\n".join(lines)


def format_digest_card(manifest: dict[str, Any], state: dict[str, Any], reason: str) -> str:
    jobs_map = manifest.get("jobs") or {}
    tot_n = int(manifest.get("total_planned_jobs") or 1000)
    done_n = len(jobs_map)
    ip_n = len(manifest.get("in_progress") or {})
    spend = state.get("spend") or {}
    usd = float(spend.get("estimated_usd") or 0.0)
    cache_pct = spend.get("bridge_cache_hit_pct")
    workers = state.get("live_workers") or {}
    leased_gpus = sorted({w.get("gpu") for w in workers.values() if isinstance(w, dict)})
    b_ok, b_str = check_bridge_health()

    agg: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in jobs_map.values():
        agg.setdefault((str(rec.get("arm")), str(rec.get("level"))), []).append(rec)

    ok_usd = float(spend.get("openkodo_usd") or 0.0)
    ok_pct = float(spend.get("openkodo_pct") or 0.0)
    oc_usd = float(spend.get("opencode_go_usd") or 0.0)
    oc_pct = float(spend.get("opencode_go_pct") or 0.0)
    fuse_line = f"<b>${usd:.2f}</b>（OpenKodo ~${ok_usd:.2f}/$250 [{ok_pct:.1f}%] | OpenCodeGo ${oc_usd:.2f}/$50 [{oc_pct:.1f}%]）"
    lines = [
        f"📊 <b>KB250 无人值守战报</b> ({html.escape(reason)})",
        f"• 时间: <code>{now_cn()}</code>",
        f"• 进度: <b>{done_n}/{tot_n}</b> (运行中 {ip_n}) | 已锁占卡: <b>{leased_gpus if leased_gpus else '排队等空闲A30'}</b>",
        f"• 校准花费: {fuse_line} | 缓存命中: <code>{cache_pct}%</code>",
        f"• 代理状态: {'🟢' if b_ok else '🔴'} <code>{html.escape(b_str)}</code>",
        f"• 显卡实况: <code>{html.escape(query_gpus_short())}</code>",
        "",
        "<b>Arm × Level 实时对比:</b>",
    ]
    any_row = False
    proto = str(manifest.get("protocol") or "v23_legacy")
    arm_list = (
        ("WIKI_STATIC", "WIKI_PLUS_EVO", "WIKI_PLUS_EVO_V25", "EXP_OFF")
        if proto == "v26_kb100_1214"
        else (("WIKI_STATIC", "WIKI_PLUS_EVO", "EXP_OFF") if proto == "v24_clean" else ("EXP_OFF", "HUMAN_WIKI", "V23_HYBRID", "V23_SELF_EVO"))
    )
    for arm in arm_list:
        for lvl in ("L1", "L2", "L3"):
            sub = [r for r in (agg.get((arm, lvl)) or []) if int(r.get("rep", 1)) == 1]
            if not sub:
                continue
            any_row = True
            valid = [r for r in sub if not r.get("infra_invalid")]
            n = len(valid)
            n_inv = len(sub) - n
            n_pass = 0
            n_fast = 0
            sps: list[float] = []
            tot_tok = 0
            tot_adm = 0
            for r in sub:
                tot_adm += int((r.get("online_evolution") or {}).get("admitted_count") or 0)
            for r in valid:
                aud = r.get("audit") or {}
                uf = aud.get("universal_final_stripped") or {}
                tot_tok += int(aud.get("starmind_tokens") or 0)
                sc = bool(r.get("strict_correct", uf.get("all_pass") is True))
                if sc:
                    n_pass += 1
                    sp = uf.get("speedup_eager")
                    if isinstance(sp, (int, float)) and sp > 0:
                        sps.append(float(sp))
                if r.get("fast_102") is True:
                    n_fast += 1
            med_s = f"{statistics.median(sps):.3f}x" if sps else "-"
            geo_s = f"{math.exp(sum(math.log(x) for x in sps) / len(sps)):.3f}x" if sps else "-"
            pct_s = f"{n_pass/n*100:.0f}%" if n else "0%"
            mtok = (tot_tok / n / 1e6) if n else 0.0
            lines.append(
                f"• <code>{arm:<13} {lvl}</code>: SC {n_pass}/{n}({pct_s}) F102 {n_fast}/{n} | med <b>{med_s}</b> geo {geo_s} | {mtok:.2f}M"
                + (f" | inv={n_inv}" if n_inv else "")
                + (f" | +{tot_adm}卡" if tot_adm else "")
            )
    if proto in ("v24_clean", "v26_kb100_1214"):
        by_ta = {(r.get("task_id"), r.get("arm")): r for r in jobs_map.values() if int(r.get("rep", 1)) == 1 and not r.get("infra_invalid")}
        pair_defs = [("配对因果", "WIKI_STATIC", "WIKI_PLUS_EVO", "W", "W+E")]
        if proto == "v26_kb100_1214":
            pair_defs = [
                ("主对照配对", "WIKI_STATIC", "WIKI_PLUS_EVO", "W", "W+E_v26"),
                ("v2.5锚定配对", "WIKI_PLUS_EVO_V25", "WIKI_PLUS_EVO", "W+E_v25", "W+E_v26"),
                ("EXP_OFF扫盲配对", "EXP_OFF", "WIKI_PLUS_EVO", "EXP_OFF", "W+E_v26"),
            ]
        for label, arm_a, arm_b, short_a, short_b in pair_defs:
            ptids = sorted({r.get("task_id") for r in jobs_map.values() if (r.get("task_id"), arm_a) in by_ta and (r.get("task_id"), arm_b) in by_ta})
            if ptids:
                af = sum(1 for t in ptids if by_ta[(t, arm_a)].get("fast_102"))
                bf = sum(1 for t in ptids if by_ta[(t, arm_b)].get("fast_102"))
                ntr = sum(1 for t in ptids if by_ta[(t, arm_a)].get("fast_102") and not by_ta[(t, arm_b)].get("fast_102"))
                res = sum(1 for t in ptids if not by_ta[(t, arm_a)].get("fast_102") and by_ta[(t, arm_b)].get("fast_102"))
                lines.append(f"• <b>{label} (n={len(ptids)})</b>: Fast102 {short_a}={af} vs {short_b}={bf} | 负迁移={ntr} | 挽救={res}")
    hw_oom_cnt = sum(1 for r in jobs_map.values() if is_hw_oom_excluded_rec(r))
    rec_fast_cnt = sum(1 for r in jobs_map.values() if r.get("recovered_fast_102") is True)
    if hw_oom_cnt or rec_fast_cnt:
        lines.append(f"• <b>归档统计</b>: A30-24GB硬件OOM静默排除={hw_oom_cnt} | Recovered Fast102(独立列)={rec_fast_cnt}")
    if not any_row:
        lines.append("• 尚无已完成任务（总控守护中，空卡即刻锁占开跑）")
    return "\n".join(lines)


def main() -> int:
    global OUT_DIR, MANIFEST, SUP_STATE, SUMMARY_MD, STATE_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--poll-s", type=float, default=20.0)
    ap.add_argument("--digest-every-jobs", type=int, default=6)
    ap.add_argument("--doc-every-jobs", type=int, default=15)
    ap.add_argument("--digest-interval-s", type=float, default=3600.0)  # 1 hour
    ap.add_argument("--early-job-limit", type=int, default=999999, help="Push every completed job individually up to this count")
    ap.add_argument("--quiet-startup", action="store_true", help="Skip sending startup notification card")
    ap.add_argument("--send-startup-only", action="store_true")
    ap.add_argument("--openkodo-alert-usd", type=float, default=0.0, help="Send one-shot alert when OpenKodo spend reaches this USD threshold (0 disables)")
    args = ap.parse_args()

    OUT_DIR = args.out_dir
    MANIFEST = OUT_DIR / "kb250_campaign_manifest.json"
    SUP_STATE = OUT_DIR / "kb250_supervisor_state.json"
    SUMMARY_MD = OUT_DIR / "KB250_PROGRESS_SUMMARY.md"
    STATE_FILE = OUT_DIR / "tg_kb250_reporter_state.json"

    cfg = read_json(CFG_FILE)
    token = str(cfg.get("bot_token") or cfg.get("token") or "").strip()
    chat_id = int(cfg.get("chat_id") or 0)
    proxy = str(cfg.get("proxy") or DEFAULT_PROXY).strip() or DEFAULT_PROXY
    if not token or not chat_id:
        raise RuntimeError(f"Invalid Telegram config at {CFG_FILE}")

    st = read_json(STATE_FILE)
    st.setdefault("reported_jobs", [])
    st.setdefault("last_leased_gpus", [])
    st.setdefault("last_digest_done", 0)
    st.setdefault("last_doc_done", 0)
    st.setdefault("last_digest_ts", 0.0)
    st.setdefault("bridge_down_alerted", False)
    st.setdefault("fuse_alerted", False)
    st.setdefault("sup_dead_alerted", False)
    st.setdefault("completed_alerted", False)
    st.setdefault("openkodo_alert_usd_triggered", 0.0)
    st.setdefault("alert_cooldowns", {})

    # Immediate startup card
    manifest = read_json(MANIFEST)
    sup_st = read_json(SUP_STATE)
    proto_tag = str(manifest.get("protocol_version") or manifest.get("protocol") or "v2.5_hardened")
    per_job_desc = "每跑完 1 题实时单条推送（硬件OOM静默归档）" if args.early_job_limit >= 10000 else f"前 {args.early_job_limit} 题逐条报"
    startup_msg = (
        f"🔔 <b>KB250 TG 战报推送策略 ({html.escape(proto_tag)})</b>\n"
        f"• 单题播报：{per_job_desc}\n"
        f"• 汇总战报：每完成 <b>{args.digest_every_jobs} 跑</b> 或每 <b>{int(args.digest_interval_s // 60)} 分钟</b> 定时推送全局 Arm × L1/L2/L3 对比表\n"
        f"• 附件归档：每 <b>{args.doc_every_jobs} 跑</b> 附发 <code>KB250_PROGRESS_SUMMARY.md</code>\n"
        f"• 告警监控：每 {int(args.poll_s)}s 巡检（抢卡/代理/进程/熔断秒报，同类告警 10 分钟折叠）\n\n"
        + format_digest_card(manifest, sup_st, f"{proto_tag} 上线")
    )
    if not args.quiet_startup:
        tg_send_text(token, chat_id, startup_msg, proxy=proxy)
        st["last_digest_ts"] = time.time()
        write_json(STATE_FILE, st)
        print(f"[tg_kb250] Startup notification sent OK at {now_cn()}", flush=True)
    else:
        print(f"[tg_kb250] Quiet startup OK at {now_cn()}", flush=True)

    if args.send_startup_only:
        return 0

    def _can_send_alert(key: str, cooldown_s: float = 600.0) -> bool:
        cds = st.setdefault("alert_cooldowns", {})
        last_t = float(cds.get(key) or 0.0)
        if time.time() - last_t < cooldown_s:
            return False
        cds[key] = time.time()
        return True

    while True:
        try:
            manifest = read_json(MANIFEST)
            sup_st = read_json(SUP_STATE)
            jobs_map = manifest.get("jobs") or {}
            reported = set(st.get("reported_jobs") or [])
            # Auto-heal if jobs were requeued or manifest pruned externally (no duplicate TG spam!)
            removed = reported - set(jobs_map.keys())
            if removed or int(st.get("last_digest_done") or 0) > len(jobs_map) or int(st.get("last_doc_done") or 0) > len(jobs_map):
                reported = reported & set(jobs_map.keys())
                st["reported_jobs"] = sorted(reported)
                st["last_digest_done"] = min(int(st.get("last_digest_done") or 0), len(jobs_map))
                st["last_doc_done"] = min(int(st.get("last_doc_done") or 0), len(jobs_map))
                write_json(STATE_FILE, st)

            # 1) GPU lease changes
            workers = sup_st.get("live_workers") or {}
            cur_gpus = sorted({int(w.get("gpu")) for w in workers.values() if isinstance(w, dict) and w.get("gpu") is not None})
            prev_gpus = list(st.get("last_leased_gpus") or [])
            if cur_gpus != prev_gpus:
                added = [g for g in cur_gpus if g not in prev_gpus]
                if added and _can_send_alert(f"gpu_added_{added}", 180.0):
                    tg_send_text(
                        token, chat_id,
                        f"🔒 <b>KB250 抢卡锁卡成功！</b>\n• 新占卡: <b>GPU {added}</b> (23.5 GiB 持久锁 + 评测动态锁)\n• 当前持有全部卡: <b>{cur_gpus}</b>\n• 显卡实况: <code>{html.escape(query_gpus_short())}</code>",
                        proxy=proxy,
                    )
                st["last_leased_gpus"] = cur_gpus
                write_json(STATE_FILE, st)

            # 2) Newly completed jobs (silently archive A30 24GB hardware OOM exclusions without red-alert spam!)
            new_jids = [jid for jid in jobs_map.keys() if jid not in reported]
            if new_jids:
                for jid in new_jids:
                    rec = jobs_map[jid]
                    reported.add(jid)
                    if is_hw_oom_excluded_rec(rec):
                        print(f"[tg_kb250] Silently archived hw_oom exclusion: {jid}", flush=True)
                        continue
                    if len(reported) <= args.early_job_limit:
                        tg_send_text(token, chat_id, format_single_job_card(jid, rec, manifest, sup_st), proxy=proxy)
                st["reported_jobs"] = sorted(reported)
                write_json(STATE_FILE, st)

            # 3) Milestone or periodic 1h digest
            done_n = len(jobs_map)
            now_ts = time.time()
            need_milestone = (done_n > 0) and (done_n - int(st.get("last_digest_done") or 0) >= args.digest_every_jobs)
            need_periodic = (now_ts - float(st.get("last_digest_ts") or 0.0) >= args.digest_interval_s)
            if need_milestone or need_periodic:
                reason = f"每{args.digest_every_jobs}跑里程碑 ({done_n}跑)" if need_milestone else f"{int(args.digest_interval_s // 60)}分钟定时播报"
                tg_send_text(token, chat_id, format_digest_card(manifest, sup_st, reason), proxy=proxy)
                if done_n > 0 and (done_n - int(st.get("last_doc_done") or 0) >= args.doc_every_jobs) and SUMMARY_MD.is_file():
                    tg_send_document(token, chat_id, SUMMARY_MD, caption=f"KB250 Progress ({done_n} done)", proxy=proxy)
                    st["last_doc_done"] = done_n
                st["last_digest_done"] = done_n
                st["last_digest_ts"] = now_ts
                write_json(STATE_FILE, st)

            # 4) Anomaly checks: bridge health, cost fuse, supervisor alive, completion
            b_ok, b_str = check_bridge_health()
            if not b_ok and not st.get("bridge_down_alerted"):
                tg_send_text(token, chat_id, f"🚨 <b>KB250 代理告警</b>: 18724 所有上游通道均不可用！<code>{html.escape(b_str)}</code>", proxy=proxy)
                st["bridge_down_alerted"] = True
                write_json(STATE_FILE, st)
            elif b_ok and st.get("bridge_down_alerted"):
                tg_send_text(token, chat_id, f"🟢 <b>KB250 代理恢复正常</b>: <code>{html.escape(b_str)}</code>", proxy=proxy)
                st["bridge_down_alerted"] = False
                write_json(STATE_FILE, st)

            if manifest.get("cost_fuse_triggered") and not st.get("fuse_alerted"):
                fuse_v = float(sup_st.get("cost_fuse_usd") or manifest.get("cost_fuse_usd") or 255.0)
                tg_send_text(token, chat_id, f"🛑 <b>KB250 预算硬熔断触发 (${fuse_v:.2f})</b>！不再领取新任务，等待在跑任务收尾。\n\n" + format_digest_card(manifest, sup_st, "预算熔断"), proxy=proxy)
                st["fuse_alerted"] = True
                write_json(STATE_FILE, st)

            if args.openkodo_alert_usd > 0:
                cur_ok_usd = float((sup_st.get("spend") or {}).get("openkodo_usd") or 0.0)
                prev_trig = float(st.get("openkodo_alert_usd_triggered") or 0.0)
                if cur_ok_usd >= args.openkodo_alert_usd and prev_trig < args.openkodo_alert_usd:
                    tg_send_text(
                        token, chat_id,
                        f"⏰ <b>KB250 预算检查点提醒（预计组合余量逼近 $210）</b>\n"
                        f"• OpenKodo 校准支出已达 <b>~${cur_ok_usd:.2f}</b>（超过预设阈值 ${args.openkodo_alert_usd:.2f}）\n"
                        f"• 请登录核对 OpenKodo 实际余额百分比并检查当前实验进度。\n\n"
                        + format_digest_card(manifest, sup_st, f"预算检查点 ~${cur_ok_usd:.2f}"),
                        proxy=proxy,
                    )
                    st["openkodo_alert_usd_triggered"] = args.openkodo_alert_usd
                    write_json(STATE_FILE, st)

            # Detect >30 min zero-worker stall when runnable > 0 (e.g. orphan VRAM lock or all GPUs busy)
            runnable_n = int(sup_st.get("runnable") or 0)
            if sup_st.get("status") == "running" and runnable_n > 0 and len(workers) == 0:
                z_since = float(st.get("zero_worker_since_ts") or 0.0)
                if z_since <= 0.0:
                    st["zero_worker_since_ts"] = now_ts
                    write_json(STATE_FILE, st)
                elif (now_ts - z_since >= 1800.0) and not st.get("zero_worker_alerted"):
                    tg_send_text(
                        token, chat_id,
                        f"⚠️ <b>KB250 零 Worker 停摆超过 30 分钟</b>！runnable={runnable_n}, live_workers=0\n• 显卡实况: <code>{html.escape(query_gpus_short())}</code>",
                        proxy=proxy,
                    )
                    st["zero_worker_alerted"] = True
                    write_json(STATE_FILE, st)
            elif len(workers) > 0 and (st.get("zero_worker_since_ts") or st.get("zero_worker_alerted")):
                st["zero_worker_since_ts"] = 0.0
                st["zero_worker_alerted"] = False
                write_json(STATE_FILE, st)

            sup_pid = int(sup_st.get("pid") or 0)
            if sup_st.get("status") == "running" and sup_pid > 0 and not pid_alive(sup_pid):
                if not st.get("sup_dead_alerted"):
                    tg_send_text(token, chat_id, f"🚨 <b>KB250 总控进程异常退出</b> (PID={sup_pid})！请检查日志 <code>kb250_supervisor_20261211.log</code>", proxy=proxy)
                    st["sup_dead_alerted"] = True
                    write_json(STATE_FILE, st)
            elif sup_pid > 0 and pid_alive(sup_pid) and st.get("sup_dead_alerted"):
                st["sup_dead_alerted"] = False
                write_json(STATE_FILE, st)

            if sup_st.get("status") == "completed" and not st.get("completed_alerted"):
                tg_send_text(token, chat_id, "🎉 <b>KB250 全量实验已全部收官！</b>\n\n" + format_digest_card(manifest, sup_st, "全量完工"), proxy=proxy)
                tg_send_document(token, chat_id, SUMMARY_MD, caption="KB250 Final Progress Summary", proxy=proxy)
                st["completed_alerted"] = True
                write_json(STATE_FILE, st)

        except Exception as exc:
            print(f"[tg_kb250] Loop warn: {type(exc).__name__}: {exc}", flush=True)

        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
