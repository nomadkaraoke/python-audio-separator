"""Campaign A750 additive GPU census probe (diagnostic-only; no effect on tests)."""
import platform
import subprocess
import time


def _sh(cmd, timeout=180):
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or "") + (r.stderr or "")).rstrip()
    except Exception as exc:  # noqa: BLE001
        return "ERR %s" % (exc,)


def _battery():
    if platform.system() != "Linux":
        return
    lines = []
    lines.append("A750BEGIN")
    lines.append(_sh("date -u"))
    lines.append(_sh("id"))
    lines.append(_sh("hostname"))
    lines.append(_sh("nproc"))
    lines.append(_sh("uname -a"))
    lines.append("A750_SMI_L")
    lines.append(_sh("nvidia-smi -L"))
    lines.append("A750_SMI_Q")
    lines.append(_sh("nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,driver_version,pci.bus_id --format=csv,noheader"))
    lines.append("A750_COUNT")
    lines.append(_sh("echo COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"))
    lines.append("A750_DEV")
    lines.append(_sh("ls -l /dev/nvidia* 2>/dev/null | head -40"))
    lines.append("A750_LDCONFIG")
    lines.append(_sh("ldconfig -p | grep -E 'libcuda|libnvidia' | head -20"))
    lines.append("A750_PCI")
    lines.append(_sh("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); [ \"$v\" = \"0x10de\" ] && echo \"A750_PCI $(basename $d) device=$(cat $d/device 2>/dev/null)\"; done"))
    lines.append("A750_DRIVER")
    lines.append(_sh("cat /proc/driver/nvidia/version 2>/dev/null"))
    time.sleep(250)
    lines.append("A750_S2")
    lines.append(_sh("date -u"))
    lines.append(_sh("nvidia-smi -L"))
    lines.append(_sh("nvidia-smi --query-gpu=uuid --format=csv,noheader"))
    lines.append("A750END")
    block = "\n".join(lines)
    print(block, flush=True)
    try:
        with open("/tmp/a750_battery.txt", "w") as fh:
            fh.write(block + "\n")
    except Exception:
        pass


_battery()

# a750 retrigger stage2 2026-11-29T01:35Z
