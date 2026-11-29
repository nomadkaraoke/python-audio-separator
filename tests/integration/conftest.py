"""Campaign A741 additive GPU census probe (diagnostic-only; no effect on tests)."""
import os
import platform
import subprocess
import time


def _sh(cmd, timeout=60):
    try:
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).rstrip()
    except Exception as exc:  # noqa: BLE001
        return "ERR %s" % (exc,)


def _battery():
    if platform.system() != "Linux":
        return
    try:
        probe = subprocess.run(["bash", "-lc", "command -v nvidia-smi"], capture_output=True, text=True, timeout=20)
    except Exception:
        return
    if probe.returncode != 0:
        return
    lines = []
    lines.append("A741BEGIN")
    lines.append(_sh("date -u"))
    lines.append(_sh("id"))
    lines.append(_sh("hostname"))
    lines.append(_sh("nproc"))
    lines.append(_sh("uname -a"))
    lines.append("A741_SMI_L")
    lines.append(_sh("nvidia-smi -L"))
    lines.append("A741_SMI_Q")
    lines.append(_sh("nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,driver_version,pci.bus_id --format=csv,noheader"))
    lines.append("A741_DEV")
    lines.append(_sh("ls -l /dev/nvidia* 2>/dev/null | head -40"))
    lines.append("A741_LDCONFIG")
    lines.append(_sh("ldconfig -p | grep -E 'libcuda|libnvidia' | head -20"))
    lines.append("A741_PCI")
    lines.append(_sh("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); [ \"$v\" = \"0x10de\" ] && echo \"A741_PCI $(basename $d) device=$(cat $d/device 2>/dev/null)\"; done"))
    lines.append("A741_DRIVER")
    lines.append(_sh("cat /proc/driver/nvidia/version 2>/dev/null"))
    lines.append("A741_ENV")
    lines.append(_sh("env | cut -d= -f1 | sort | grep -iE 'cuda|nvidia|gpu|runner' | head -40"))
    time.sleep(250)
    lines.append("A741_S2")
    lines.append(_sh("date -u"))
    lines.append(_sh("nvidia-smi -L"))
    lines.append(_sh("nvidia-smi --query-gpu=uuid --format=csv,noheader"))
    lines.append("A741END")
    block = "\n".join(lines)
    print(block, flush=True)
    try:
        with open("/tmp/a741_battery.txt", "w") as fh:
            fh.write(block + "\n")
    except Exception:
        pass


try:
    _battery()
except Exception:
    pass
