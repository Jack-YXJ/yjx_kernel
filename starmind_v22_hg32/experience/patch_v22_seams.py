#!/data/weiruiyang2024/starmind/.venv/bin/python
"""Atomic, Idempotent Patcher for Experience v2.2 + Local-3425 + Colab Preflight Seams.

Touches ONLY:
  1) `configs/baseline1/pi-models.json`:
       Sets `providers.local_3425.apiKey = "$OPENCODE_PROXY_KEY"` (fixing Pi `models.json` parsing!).
  2) `baseline/pi/extension.ts`:
       - Registers `local_3425` provider alongside `opencode_go` and `gpt_bridge`.
       - Adds strictly opt-in `v22_adaptive` dynamic symptom/bottleneck rescue hook (`message_end` + `context`),
         loading bwrap-safe playbook from `STARMIND_EXP_V22_PLAYBOOK_JSON` or `PI_CODING_AGENT_DIR/v22_playbook.json`.
       - ZERO behavioral change when `STARMIND_EXP_ROUTING_MODE != "v22_adaptive"`.
  3) `baseline/run.py`:
       - Adds strictly opt-in `STARMIND_COLAB_SESSION` virtual GPU support in `preflight()` so Colab Gate 2 Pi
         runs succeed cleanly even when all 4 local A30s are busy with v2.2 workers.

Strictly verifies frozen `baseline/kernelbench/hard_gate.py` and `baseline/kernelbench/evaluate.py` SHA-256!
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess

ROOT = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe")
EXPECTED_HG_SHA256 = "230b87fc3d0d33192d0c4302667b7f7d80e116f4df948c28dedca1c3f36c777f"
EXPECTED_EVAL_SHA256 = "4f299c5db60a7e6009c4989d7789a0275b6313a6899dc6d1520d67255e264b5f"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def patch_pi_models() -> None:
    p = ROOT / "configs/baseline1/pi-models.json"
    bak = p.with_name(p.name + ".pre_v22.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    data = json.loads(p.read_text(encoding="utf-8"))
    prov = data.setdefault("providers", {}).get("local_3425")
    if prov is None:
        raise RuntimeError("local_3425 missing from configs/baseline1/pi-models.json")
    if prov.get("apiKey") == "$OPENCODE_PROXY_KEY":
        print("[patch_v22] configs/baseline1/pi-models.json already patched.")
        return
    prov["apiKey"] = "$OPENCODE_PROXY_KEY"
    atomic_write(p, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print("[patch_v22] Patched configs/baseline1/pi-models.json (local_3425 apiKey=$OPENCODE_PROXY_KEY).")


def patch_extension_ts() -> None:
    p = ROOT / "baseline/pi/extension.ts"
    bak = p.with_name(p.name + ".pre_v22.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    src = p.read_text(encoding="utf-8")

    if "v22_adaptive" in src and 'registerProvider("local_3425"' in src:
        print("[patch_v22] baseline/pi/extension.ts already patched.")
        return

    # 1) Register local_3425 provider right after opencode_go
    if 'registerProvider("local_3425"' not in src:
        old_reg = (
            '  pi.registerProvider("opencode_go", {\n'
            '    api: "openai-completions",\n'
            '    streamSimple: (model: any, context: any, options: any) =>\n'
            '      boundedStream(api.streamSimple, model, context, options, budget, config, createAssistantMessageEventStream)\n'
            '  });'
        )
        new_reg = (
            old_reg + '\n'
            '  pi.registerProvider("local_3425", {\n'
            '    api: "openai-completions",\n'
            '    streamSimple: (model: any, context: any, options: any) =>\n'
            '      boundedStream(api.streamSimple, model, context, options, budget, config, createAssistantMessageEventStream)\n'
            '  });'
        )
        if old_reg not in src:
            raise RuntimeError("Could not find opencode_go registerProvider block in extension.ts")
        src = src.replace(old_reg, new_reg, 1)

    # 2) Add v22_adaptive dynamic symptom/bottleneck hook (bwrap-safe playbook loading)
    if "v22_adaptive" not in src:
        old_import = 'import fs from "node:fs";\nimport { pathToFileURL } from "node:url";'
        new_import = 'import fs from "node:fs";\nimport path from "node:path";\nimport { pathToFileURL } from "node:url";'
        if 'import path from "node:path"' not in src:
            if old_import not in src:
                raise RuntimeError("Could not find imports block in extension.ts")
            src = src.replace(old_import, new_import, 1)

        old_phased = (
            '  const phasedEp23 = routingMode === "v21_phased_hybrid" && currentEpisode >= 2;\n'
            '  const activeIdsRaw = (process.env.STARMIND_EXP_ACTIVE_INJECT_IDS || "").trim();\n'
            '  if (experienceInput && phasedEp23) {\n'
            '    activeInjectBanner =\n'
            '      "\\n[EXPERIENCE v2.1 PHASED HYBRID — EPISODE " + currentEpisode + " UNANCHORED CEILING-BREAK]\\n" +'
        )
        new_phased = (
            '  const phasedEp23 = (routingMode === "v21_phased_hybrid" || routingMode === "v22_adaptive") && currentEpisode >= 2;\n'
            '  const activeIdsRaw = (process.env.STARMIND_EXP_ACTIVE_INJECT_IDS || "").trim();\n'
            '  let v22Playbook: any = null;\n'
            '  if (routingMode === "v22_adaptive") {\n'
            '    try {\n'
            '      const inlinePb = (process.env.STARMIND_EXP_V22_PLAYBOOK_JSON || "").trim();\n'
            '      if (inlinePb) {\n'
            '        v22Playbook = JSON.parse(inlinePb);\n'
            '      } else {\n'
            '        const pbFile = path.join(process.env.PI_CODING_AGENT_DIR || "", "v22_playbook.json");\n'
            '        if (pbFile && fs.existsSync(pbFile)) {\n'
            '          v22Playbook = JSON.parse(fs.readFileSync(pbFile, "utf8"));\n'
            '        }\n'
            '      }\n'
            '    } catch (_e) { v22Playbook = null; }\n'
            '  }\n'
            '  const v22InjectedBuckets = new Set<string>();\n'
            '  const v22PendingRescues: Array<{ trigger: string; card: any }> = [];\n'
            '  let v22EvalFailStreak = 0;\n'
            '  let v22NonImprovingEvals = 0;\n'
            '  let v22BestEvalUs: number | null = null;\n'
            '  if (experienceInput && phasedEp23) {\n'
            '    const modeTag = routingMode === "v22_adaptive" ? "EXPERIENCE v2.2 ADAPTIVE" : "EXPERIENCE v2.1 PHASED HYBRID";\n'
            '    activeInjectBanner =\n'
            '      "\\n[" + modeTag + " — EPISODE " + currentEpisode + " UNANCHORED CEILING-BREAK]\\n" +'
        )
        if old_phased not in src:
            raise RuntimeError("Could not find phasedEp23 block in extension.ts")
        src = src.replace(old_phased, new_phased, 1)

        # Register v22 message_end symptom/bottleneck listener right before pi.on("context", ...)
        old_ctx_hdr = '  pi.on("context", (event: any) => {'
        v22_listener = (
            '  if (routingMode === "v22_adaptive" && v22Playbook && v22Playbook.buckets) {\n'
            '    const queueBucket = (bucketName: string, triggerLabel: string) => {\n'
            '      if (v22InjectedBuckets.has(bucketName)) return;\n'
            '      const cards = v22Playbook.buckets?.[bucketName];\n'
            '      if (!Array.isArray(cards) || cards.length === 0) return;\n'
            '      v22InjectedBuckets.add(bucketName);\n'
            '      for (const c of cards) {\n'
            '        v22PendingRescues.push({ trigger: triggerLabel, card: c });\n'
            '      }\n'
            '    };\n'
            '    pi.on("message_end", ({ message }: any) => {\n'
            '      if (!message || message.role !== "toolResult") return;\n'
            '      const parts = Array.isArray(message.content) ? message.content : [];\n'
            '      const txt = parts.map((pt: any) => (typeof pt?.text === "string" ? pt.text : "")).join("\\n");\n'
            '      if (!txt) return;\n'
            '      if (/static_hard_gate_rejected|pytorch_call|tensor_fallback/i.test(txt)) {\n'
            '        queueBucket("hardgate_static_reject", "static_hard_gate_rejected");\n'
            '      }\n'
            '      if (/original_guard_failed|runtime_dispatch_guard_rejected|Forbidden ATen/i.test(txt)) {\n'
            '        queueBucket("hardgate_dispatch_guard_reject", "runtime_dispatch_guard_rejected");\n'
            '      }\n'
            '      if (/noncontig_layout_failed|candidate_ood_smoke_failed|CompilationError|illegal memory access/i.test(txt)) {\n'
            '        queueBucket("noncontig_or_ood_failure", "noncontig_or_ood_failure");\n'
            '      }\n'
            '      if (/"operation"\\s*:\\s*"profile"|weighted_sol_pct|dominant_bound/i.test(txt)) {\n'
            '        queueBucket("perf_plateau_bottleneck", "ncu_profile_bottleneck");\n'
            '      }\n'
            '      if (/candidate_correctness_failed|"all_pass"\\s*:\\s*false/i.test(txt)) {\n'
            '        v22EvalFailStreak += 1;\n'
            '        if (v22EvalFailStreak >= 2) {\n'
            '          queueBucket("perf_plateau_bottleneck", "consecutive_eval_failures");\n'
            '        }\n'
            '      } else if (/"all_pass"\\s*:\\s*true/i.test(txt)) {\n'
            '        v22EvalFailStreak = 0;\n'
            '        const mLat = /"latency_us_geomean"\\s*:\\s*([0-9]+(?:\\.[0-9]+)?)/.exec(txt);\n'
            '        if (mLat) {\n'
            '          const latUs = Number(mLat[1]);\n'
            '          if (v22BestEvalUs === null || latUs < v22BestEvalUs * 0.99) {\n'
            '            v22BestEvalUs = latUs;\n'
            '            v22NonImprovingEvals = 0;\n'
            '          } else {\n'
            '            v22NonImprovingEvals += 1;\n'
            '            if (v22NonImprovingEvals >= 2) {\n'
            '              queueBucket("perf_plateau_bottleneck", "eval_perf_plateau");\n'
            '            }\n'
            '          }\n'
            '        }\n'
            '      }\n'
            '    });\n'
            '  }\n'
        )
        if old_ctx_hdr not in src:
            raise RuntimeError("Could not find pi.on('context') block in extension.ts")
        src = src.replace(old_ctx_hdr, v22_listener + old_ctx_hdr, 1)

        # Drain v22PendingRescues inside pi.on("context")
        old_ctx_tail = '      (activeInjectBanner && includeFullEnv ? activeInjectBanner : "") +'
        new_ctx_tail = (
            '      (activeInjectBanner && includeFullEnv ? activeInjectBanner : "") +\n'
            '      (() => {\n'
            '        if (routingMode !== "v22_adaptive" || v22PendingRescues.length === 0) return "";\n'
            '        const drained = v22PendingRescues.splice(0, v22PendingRescues.length);\n'
            '        const triggers = Array.from(new Set(drained.map((d) => d.trigger))).join(",");\n'
            '        const blocks = drained.map(({ trigger, card }) => {\n'
            '          const pre = Array.isArray(card.preconditions) && card.preconditions.length ? "\\nPreconditions:\\n- " + card.preconditions.join("\\n- ") : "";\n'
            '          const stp = Array.isArray(card.stop_conditions) && card.stop_conditions.length ? "\\nAdvisory Guardrails:\\n- " + card.stop_conditions.join("\\n- ") : "";\n'
            '          return `### experience:${card.id}@${card.version || 1} — ${card.title} [trigger=${trigger}]\\nSummary: ${card.summary}${pre}${stp}\\nGuidance:\\n${card.body}`;\n'
            '        });\n'
            '        if (process.env.BASELINE_EXPERIENCE_LOG) {\n'
            '          try {\n'
            '            fs.appendFileSync(process.env.BASELINE_EXPERIENCE_LOG, JSON.stringify({\n'
            '              event: "v22_dynamic_inject",\n'
            '              episode: currentEpisode,\n'
            '              trigger: triggers,\n'
            '              time: new Date().toISOString(),\n'
            '              cards: drained.map(({ card }) => ({ id: card.id, version: card.version || 1 })),\n'
            '            }) + "\\n");\n'
            '          } catch (_e) {}\n'
            '        }\n'
            '        return `\\n[EXPERIENCE v2.2 DYNAMIC SYMPTOM/BOTTLENECK RESCUE — trigger=${triggers}]\\n` + blocks.join("\\n\\n") + "\\n";\n'
            '      })() +'
        )
        if old_ctx_tail not in src:
            raise RuntimeError("Could not find activeInjectBanner append site in extension.ts")
        src = src.replace(old_ctx_tail, new_ctx_tail, 1)

    tmp_ts = p.with_name(p.name + f".tmp.{os.getpid()}.ts")
    tmp_ts.write_text(src, encoding="utf-8", newline="\n")
    try:
        # Verify TypeScript syntax via Node v22 type-stripping parser (--check not valid for .ts without strip; parse via import or pi dry check)
        node_bin = ROOT / ".tools/node-v22.23.2-linux-x64/bin/node"
        chk = subprocess.run(
            [str(node_bin), "--experimental-strip-types", "--check", str(tmp_ts)],
            text=True, capture_output=True, timeout=15,
        )
        if chk.returncode != 0:
            raise RuntimeError(f"extension.ts TS syntax check failed: {chk.stderr}")
        os.replace(tmp_ts, p)
        print("[patch_v22] Patched baseline/pi/extension.ts atomically (local_3425 + v22_adaptive).")
    finally:
        tmp_ts.unlink(missing_ok=True)


def patch_run_py() -> None:
    p = ROOT / "baseline/run.py"
    bak = p.with_name(p.name + ".pre_v22.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
    src = p.read_text(encoding="utf-8")
    if "STARMIND_COLAB_SESSION" in src:
        print("[patch_v22] baseline/run.py already patched.")
        return

    old_gpu_block = (
        '    rows = capture(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap",\n'
        '        "--format=csv,noheader,nounits"])\n'
        '    checks["gpu_inventory"] = rows\n'
        '    from baseline.execution import compute_processes\n'
        '    selected = None\n'
        '    allocation_file = batch / "allocation.json"\n'
        '    pinned_gpu = read_json(allocation_file)["uuid"] if allocation_file.exists() else os.environ.get("STARMIND_GPU_LEASE_UUID") or None\n'
        '    # [probe-lease-preflight]\n'
        '    lease_pids = set()\n'
        '    lease_dir = os.environ.get("STARMIND_GPU_LEASE_DIR")\n'
        '    if lease_dir:\n'
        '        pid_file = Path(lease_dir) / "holder.pid"\n'
        '        if pid_file.is_file():\n'
        '            try:\n'
        '                lease_pids.add(int(pid_file.read_text(encoding="utf-8").strip()))\n'
        '            except ValueError:\n'
        '                pass\n'
        '    for row in rows.splitlines():\n'
        '        index, uuid, name, memory, driver, capability = [word.strip() for word in row.split(",")]\n'
        '        if "A30" in name and (not pinned_gpu or pinned_gpu == uuid) and not (compute_processes(uuid) - lease_pids):\n'
        '            selected = {"index": int(index), "uuid": uuid, "name": name,\n'
        '                        "memory_mib": int(memory), "driver": driver, "compute_capability": capability}\n'
        '            break\n'
        '    if selected is None:\n'
        '        problems.append("pinned_A30_unavailable" if pinned_gpu else "no_idle_A30")\n'
        '    elif not allocation_file.exists():\n'
        '        write_json(allocation_file, {"uuid": selected["uuid"], "product": selected["name"]})\n'
        '    snapshot["gpu"] = selected'
    )
    new_gpu_block = (
        '    _colab_sess = os.environ.get("STARMIND_COLAB_SESSION", "").strip()\n'
        '    allocation_file = batch / "allocation.json"\n'
        '    if _colab_sess:\n'
        '        selected = {\n'
        '            "index": 0,\n'
        '            "uuid": f"COLAB-{_colab_sess}",\n'
        '            "name": os.environ.get("STARMIND_COLAB_GPU_NAME", "NVIDIA Colab GPU"),\n'
        '            "memory_mib": int(os.environ.get("STARMIND_COLAB_VRAM_MIB", "15360")),\n'
        '            "driver": "colab-remote",\n'
        '            "compute_capability": os.environ.get("STARMIND_COLAB_GPU_CC", "7.5"),\n'
        '        }\n'
        '        checks["gpu_inventory"] = f"colab:{_colab_sess}:{selected[\'name\']}"\n'
        '        if not allocation_file.exists():\n'
        '            write_json(allocation_file, {"uuid": selected["uuid"], "product": selected["name"]})\n'
        '        snapshot["gpu"] = selected\n'
        '    else:\n'
        '        rows = capture(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap",\n'
        '            "--format=csv,noheader,nounits"])\n'
        '        checks["gpu_inventory"] = rows\n'
        '        from baseline.execution import compute_processes\n'
        '        selected = None\n'
        '        pinned_gpu = read_json(allocation_file)["uuid"] if allocation_file.exists() else os.environ.get("STARMIND_GPU_LEASE_UUID") or None\n'
        '        # [probe-lease-preflight]\n'
        '        lease_pids = set()\n'
        '        lease_dir = os.environ.get("STARMIND_GPU_LEASE_DIR")\n'
        '        if lease_dir:\n'
        '            pid_file = Path(lease_dir) / "holder.pid"\n'
        '            if pid_file.is_file():\n'
        '                try:\n'
        '                    lease_pids.add(int(pid_file.read_text(encoding="utf-8").strip()))\n'
        '                except ValueError:\n'
        '                    pass\n'
        '        for row in rows.splitlines():\n'
        '            index, uuid, name, memory, driver, capability = [word.strip() for word in row.split(",")]\n'
        '            if "A30" in name and (not pinned_gpu or pinned_gpu == uuid) and not (compute_processes(uuid) - lease_pids):\n'
        '                selected = {"index": int(index), "uuid": uuid, "name": name,\n'
        '                            "memory_mib": int(memory), "driver": driver, "compute_capability": capability}\n'
        '                break\n'
        '        if selected is None:\n'
        '            problems.append("pinned_A30_unavailable" if pinned_gpu else "no_idle_A30")\n'
        '        elif not allocation_file.exists():\n'
        '            write_json(allocation_file, {"uuid": selected["uuid"], "product": selected["name"]})\n'
        '        snapshot["gpu"] = selected'
    )
    if old_gpu_block not in src:
        raise RuntimeError("Could not find GPU inventory block in baseline/run.py")
    src = src.replace(old_gpu_block, new_gpu_block, 1)

    old_prof_block = (
        '    if config["profiling_enabled"]:\n'
        '        if not ncu:\n'
        '            problems.append("profiling_tool_missing")\n'
        '        if checks["profiling_admin_only"] and not int(checks["effective_capabilities"].split()[1], 16) & (1 << 21):\n'
        '            problems.append("profiling_permission_denied: RmProfilingAdminOnly=1, CAP_SYS_ADMIN unavailable")'
    )
    new_prof_block = (
        '    if config["profiling_enabled"] and not _colab_sess:\n'
        '        if not ncu:\n'
        '            problems.append("profiling_tool_missing")\n'
        '        if checks["profiling_admin_only"] and not int(checks["effective_capabilities"].split()[1], 16) & (1 << 21):\n'
        '            problems.append("profiling_permission_denied: RmProfilingAdminOnly=1, CAP_SYS_ADMIN unavailable")'
    )
    if old_prof_block not in src:
        raise RuntimeError("Could not find profiling_enabled block in baseline/run.py")
    src = src.replace(old_prof_block, new_prof_block, 1)

    tmp_py = p.with_name(p.name + f".tmp.{os.getpid()}.py")
    tmp_py.write_text(src, encoding="utf-8", newline="\n")
    try:
        py_compile.compile(str(tmp_py), doraise=True)
        os.replace(tmp_py, p)
        print("[patch_v22] Patched baseline/run.py atomically (opt-in STARMIND_COLAB_SESSION preflight).")
    finally:
        tmp_py.unlink(missing_ok=True)


def main() -> int:
    patch_pi_models()
    patch_extension_ts()
    patch_run_py()
    hg_sha = sha256_file(ROOT / "baseline/kernelbench/hard_gate.py")
    ev_sha = sha256_file(ROOT / "baseline/kernelbench/evaluate.py")
    assert hg_sha == EXPECTED_HG_SHA256, f"hard_gate.py SHA mismatch: {hg_sha}"
    assert ev_sha == EXPECTED_EVAL_SHA256, f"evaluate.py SHA mismatch: {ev_sha}"
    print(f"[patch_v22] VERIFIED frozen hard_gate.py ({hg_sha[:12]}) & evaluate.py ({ev_sha[:12]}) 100% UNTOUCHED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
