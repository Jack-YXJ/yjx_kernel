#!/usr/bin/env python3
import json, os, subprocess, time
from datetime import datetime
from pathlib import Path

KEY = "/data/weiruiyang2024/starmind_hardgate_v3_probe/.secrets/huawei_v100s_KeyPair-14f7.pem"
DST = Path("/data/weiruiyang2024/starmind_hardgate_v3_probe/audits/experience_v2_20261125/huawei_v100s_cross_gpu")
DST.mkdir(parents=True, exist_ok=True)

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def sync_once():
    ssh_cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-i", KEY, "-p", "30275",
        "ma-user@dev-modelarts-cnsouth1.huaweicloud.com",
        "tar -cf - -C /home/ma-user/work/v100s_xval_20261208 .",
    ]
    p1 = subprocess.Popen(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-xf", "-", "-C", str(DST)], stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p1.stdout.close()
    _, err2 = p2.communicate(timeout=60)
    _, err1 = p1.communicate(timeout=60)
    return p1.returncode, p2.returncode, (err1 + err2).decode("utf-8", errors="replace").strip()

t0 = time.monotonic()
consec_fail = 0
print(f"[{now()}] Auto-sync daemon started -> {DST}", flush=True)
while time.monotonic() - t0 < 3600:
    try:
        rc1, rc2, err = sync_once()
    except Exception as ex:
        rc1, rc2, err = 1, 1, str(ex)
    if rc1 == 0 and rc2 == 0:
        consec_fail = 0
        res_p = DST / "v100s_xval_20261208_results.json"
        if res_p.is_file():
            try:
                j = json.loads(res_p.read_text(encoding="utf-8"))
                st = j.get("status")
                done = len(j.get("results") or [])
                tot = j.get("total")
                print(f"[{now()}] synced OK: status={st} done={done}/{tot}", flush=True)
                if st == "completed":
                    print(f"[{now()}] V100S sweep COMPLETED and fully synced to MyProject! Exiting cleanly.", flush=True)
                    break
            except Exception as e:
                print(f"[{now()}] synced OK (parse warn: {e})", flush=True)
    else:
        consec_fail += 1
        print(f"[{now()}] sync rc=({rc1},{rc2}) (fail #{consec_fail}): {err[:180]}", flush=True)
        if consec_fail >= 8:
            print(f"[{now()}] V100S unreachable after 8 tries; stopping sync daemon cleanly.", flush=True)
            break
    time.sleep(45)
