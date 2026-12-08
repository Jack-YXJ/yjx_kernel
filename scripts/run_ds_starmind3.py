import os
import subprocess
import time

ROOT = "/data/weiruiyang2024/yjx_kernel"
PYTHON = "/data/weiruiyang2024/starmind/.venv/bin/python"
LOG = ROOT + "/logs/ds-rounds6-20261114.log"


def free_gpu():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in text.splitlines():
        index, used, util = [part.strip() for part in line.split(",")]
        if int(used) < 500 and int(util) < 10:
            return index
    return None


def main():
    if not os.environ.get("YJX_DEEPSEEK_API_KEY"):
        raise RuntimeError("DeepSeek key missing")
    os.environ["YJX_MODEL_PROVIDER"] = "deepseek"
    os.environ["YJX_DEEPSEEK_MODEL"] = "deepseek-flash"
    os.environ["YJX_TOKEN_LIMIT"] = "4000000"
    with open(LOG, "ab", buffering=0) as log:
        for task in ("L1_P47", "L1_P48", "L1_P49"):
            gpu = None
            while gpu is None:
                gpu = free_gpu()
                if gpu is None:
                    time.sleep(20)
            run_id = "ds-c0-" + task + "-rounds6"
            log.write(("start " + task + " gpu " + gpu + "\n").encode())
            proc = subprocess.run(
                [PYTHON, "-B", "-u", "-m", "integration.direct_campaign", "--task", task,
                 "--run-id", run_id, "--device", gpu, "--condition", "C0", "--episodes", "6",
                 "--seed", "42", "--final-seed", "1042"],
                cwd=ROOT, env=os.environ, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
            log.write(("done " + task + " exit " + str(proc.returncode) + "\n").encode())
        log.write(b"all_done\n")


if __name__ == "__main__":
    main()
