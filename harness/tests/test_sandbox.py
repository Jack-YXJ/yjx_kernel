import unittest
from unittest.mock import patch

from harness.contract import EvidenceError
from harness.sandbox import build_command, require_bwrap, worker_environment


class SandboxCommandTests(unittest.TestCase):
    """Synthetic command fixtures; these do not claim bwrap ran on Windows."""
    def arguments(self):
        return dict(bwrap="/usr/bin/bwrap", python_executable="/data/owner/starmind/.venv/bin/python",
                    prefixes=["/data/owner/starmind/.venv", "/usr"], libraries=["/lib", "/lib64"],
                    harness_files=["/data/owner/yjx_kernel/harness/__init__.py", "/data/owner/yjx_kernel/harness/worker.py",
                                   "/data/owner/yjx_kernel/harness/contract.json"],
                    source="/data/owner/yjx_kernel/runs/task/candidate.py",
                    contract="/data/owner/yjx_kernel/runs/task/contract.json",
                    request_path="/data/owner/yjx_kernel/runs/task/candidate_1.inputs/request.json",
                    output_directory="/data/owner/yjx_kernel/runs/task/candidate_1",
                    gpu_nodes=["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia2"],
                    environment=worker_environment("/data/owner/starmind/.venv/bin/python", "GPU-fixture"))

    def test_empty_root_network_and_capabilities(self):
        command, _ = build_command(**self.arguments())
        self.assertIn("--unshare-all", command)
        self.assertIn("--clearenv", command)
        self.assertIn("--cap-drop", command)
        self.assertNotIn("--share-net", command)
        self.assertEqual(command[command.index("--tmpfs") + 1], "/")
        self.assertEqual(command[command.index("--remount-ro") + 1], "/")

    def test_private_proc_is_not_remounted_readonly(self):
        command, mounts = build_command(**self.arguments())
        self.assertIn("--unshare-all", command)
        self.assertEqual(command[command.index("--proc") + 1], "/proc")
        readonly_remounts = [command[index + 1] for index, argument in enumerate(command) if argument == "--remount-ro"]
        self.assertNotIn("/proc", readonly_remounts)
        self.assertNotIn("/proc", [mount["source"] for mount in mounts])

    def test_compile_cache_identity_does_not_need_host_passwd(self):
        environment = worker_environment('/usr/bin/python3', 'GPU-fixture')
        self.assertEqual(environment['USER'], 'yjx-worker')
        self.assertEqual(environment['LOGNAME'], 'yjx-worker')

    def test_runtime_libraries_are_narrow_readonly_mounts(self):
        arguments = self.arguments()
        arguments['runtime_paths'] = ['/etc/ld.so.cache', '/etc/alternatives', '/etc/localtime']
        _, mounts = build_command(**arguments)
        runtime_mounts = [mount for mount in mounts if mount['source'].startswith('/etc/')]
        self.assertEqual(len(runtime_mounts), 3)
        self.assertTrue(all(mount['type'] == 'ro-bind' for mount in runtime_mounts))
        arguments['runtime_paths'] = ['/etc']
        with self.assertRaises(EvidenceError):
            build_command(**arguments)

    def test_only_worker_output_and_its_shm_are_writable(self):
        arguments = self.arguments()
        _, mounts = build_command(**arguments)
        writable = [m["source"] for m in mounts if m["type"] == "bind"]
        self.assertEqual(writable, [arguments["output_directory"], arguments["output_directory"] + "/shm"])
        sources = {m["source"] for m in mounts}
        for forbidden in ("/", "/data", "/home", "/data/owner/starmind", "/data/owner/yjx_kernel",
                          "/data/owner/yjx_kernel/runs", "/data/owner/yjx_kernel/runs/task/reference.py"):
            self.assertNotIn(forbidden, sources)
        self.assertTrue(all(m["type"] == "ro-bind" for m in mounts if "/starmind/" in m["source"]))

    def test_inputs_have_no_writable_alias_and_harness_is_readonly(self):
        arguments = self.arguments()
        _, mounts = build_command(**arguments)
        self.assertTrue(all(m["type"] == "ro-bind" for m in mounts
                            if m["target"].startswith(("/input/", "/harness_src/"))))
        arguments["source"] = arguments["output_directory"] + "/source.py"
        with self.assertRaises(EvidenceError):
            build_command(**arguments)

    def test_single_gpu_only(self):
        arguments = self.arguments()
        command, mounts = build_command(**arguments)
        devices = [m["source"] for m in mounts if m["type"] == "dev-bind"]
        self.assertEqual(devices, arguments["gpu_nodes"])
        self.assertNotIn("/dev/nvidia0", command)
        arguments["gpu_nodes"].append("/dev/nvidia3")
        with self.assertRaises(EvidenceError):
            build_command(**arguments)

    def test_broad_python_prefix_is_rejected(self):
        for prefix in ("/", "/home", "/data/owner/yjx_kernel"):
            arguments = self.arguments()
            arguments["prefixes"] = [prefix]
            with self.assertRaises(EvidenceError):
                build_command(**arguments)

    def test_no_inherited_secrets_or_project_pythonpath(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "unit-secret-fixture", "PYTHONPATH": "/other/project",
                                       "HTTP_PROXY": "unit-proxy"}):
            env = worker_environment("/usr/bin/python3", "GPU-fixture")
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("HTTP_PROXY", env)
        self.assertTrue(all(value.startswith("/work/") for key, value in env.items()
                            if key in {"HOME", "TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"}))

    def test_missing_bwrap_and_non_linux_fail_closed(self):
        with patch("harness.sandbox.sys.platform", "linux"), patch("harness.sandbox.shutil.which", return_value=None):
            with self.assertRaises(EvidenceError):
                require_bwrap()
        with patch("harness.sandbox.sys.platform", "win32"):
            with self.assertRaises(EvidenceError):
                require_bwrap()


if __name__ == "__main__":
    unittest.main()
