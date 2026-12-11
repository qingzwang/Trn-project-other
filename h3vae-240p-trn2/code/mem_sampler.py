"""Sample neuron-monitor and keep, per logical core, the peak device (HBM) memory used by the runtime (weights + NEFFs + scratch + tensors)
and the peak host RSS-side runtime memory.  usage: python3 mem_sampler.py <out.json>   (stop with SIGTERM/kill; rewrites the file every sample)"""
import json, subprocess, sys, time
out = sys.argv[1]; peak = {}; host = {}
p = subprocess.Popen(["/opt/aws/neuron/bin/neuron-monitor"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
for line in p.stdout:
    try: d = json.loads(line)
    except Exception: continue
    for r in d.get("neuron_runtime_data", []):
        m = r["report"].get("memory_used", {}).get("neuron_runtime_used_bytes", {})
        for core, v in m.get("usage_breakdown", {}).get("neuroncore_memory_usage", {}).items():
            g = sum(v.values()) / 2 ** 30
            if g > peak.get(core, 0): peak[core] = round(g, 3)
            if g > 0: host[core] = max(host.get(core, 0), round(m.get("host", 0) / 2 ** 30, 3))
    json.dump(dict(t=time.time(), peak_device_gb_per_core=dict(sorted(peak.items(), key=lambda kv: int(kv[0]))), peak_runtime_host_gb=host), open(out, "w"))
