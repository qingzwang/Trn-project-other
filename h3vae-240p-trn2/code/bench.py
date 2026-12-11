"""Saturated load test of the H3 VAE encoder on Trainium2 (one chip = 4 logical cores by default).

  python bench.py --backend nki --cores 0-3 --mode both [--no-tiling]

Pipeline (official `encode_videos` semantics: 17-frame chunks, 256px tiles with latent blending, token drop):
  decode procs (cv2, CPU)  ->  feeder: cut clips into tile-chunks, group identical shapes into batches
  -> one device worker process per logical core (NEURON_RT_VISIBLE_CORES pinned), backend.encode(x_u8)
  -> collector: re-assemble per clip (tile blend), sample z = mean + std * eps.

Modes:
  device : all clips decoded up-front (decode excluded from the clock)  -> pure device encode throughput
  e2e    : decode runs concurrently, clock covers decode + encode       -> end-to-end throughput
Compile / NEFF load / warm-up happen before the clock starts and are reported separately.
"""
from __future__ import annotations

import argparse, glob, json, os, queue, random, sys, time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FPS = 24.0


def parse_cores(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def decode_clip(path):
    import cv2
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames)


def decode_worker(in_q, out_q):
    while True:
        item = in_q.get()
        if item is None:
            return
        idx, path = item
        out_q.put((idx, decode_clip(path)))


def make_backend(name, args):
    if name == "nki":
        from backend_nki import NkiBackend  # provided by the NKI work stream; same encode(x_u8) interface
        return NkiBackend()
    if name == "wide":
        from backend_wide import WideBackend   # full-frame windowed encoder for frames too large for one NEFF (use with --no-tiling)
        from backend_wide import WideBackend2
        return WideBackend2() if os.environ.get("H3_WIDE_V", "2") == "2" else WideBackend()
    if name == "cpu":
        import torch
        from encoder import load_encoder
        m = load_encoder(os.environ.get("H3_WEIGHTS", os.path.expanduser("~/h3_vae/model.safetensors")), "cat2d", uint8_input=True)

        class _Cpu:
            def encode(self, x):
                with torch.no_grad():
                    return m(x)

            def warmup(self, shapes, batch=1):
                pass
        return _Cpu()
    raise ValueError(name)


PACE = float(os.environ.get('H3_PACE', '0'))


def device_worker(core, args, shapes, task_q, res_q, ready_q):
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    be = make_backend(args.backend, args)
    for b in sorted({1, args.batch}):
        be.warmup(shapes, batch=b)
    ready_q.put((core, time.time() - t0))
    busy = 0.0
    wp = [{}, 0.0, time.time(), time.time()]
    get, enc = task_q.get, (lambda x: be.encode(torch.from_numpy(x)))
    if hasattr(be, "encode_pre"):
        # host preprocessing (uint8 -> normalised + padded) in a side thread so the device never waits for it
        import threading
        pq = queue.Queue(maxsize=2)

        def prod():
            while True:
                item = task_q.get()
                if item is None:
                    pq.put(None)
                    return
                pq.put((item[0], [be.preprocess(xx) for xx in item[1]]))
        threading.Thread(target=prod, daemon=True).start()
        get, enc = pq.get, be.encode_pre
    while True:
        item = get()
        if item is None:
            try:
                import torch_neuronx
                peak = torch_neuronx.max_memory_allocated() / 2 ** 30      # device (HBM) GB allocated by this core's process, peak
            except Exception:
                peak = -1.0
            res_q.put(("stat", core, busy, peak))
            return
        keys, x = item                       # keys: list of (clip, kind, chunk, tile); x: (B,T,th,tw,3) uint8 ndarray
        t0 = time.time()
        m = enc(x)
        t1 = time.time()
        busy += t1 - t0
        if PACE > 0:                         # experiment: keep the chip below its power cap by idling a fraction of each call
            time.sleep(PACE * (t1 - t0))
        # device time per tile-chunk shape over time (shows throttling / shape-dependent slowdowns)
        shp = tuple(x[0].shape[1:])
        e = wp[0].setdefault(shp, [0, 0.0]); e[0] += 1; e[1] += t1 - t0
        if t1 - wp[2] >= 30:
            n17 = sum(v[0] for k, v in wp[0].items() if k[0] > 7); t17 = sum(v[1] for k, v in wp[0].items() if k[0] > 7)
            if n17:
                det = " ".join(f"{k[0]-2}x{k[1]-2}x{k[2]-2}:{1e3*v[1]/v[0]:.0f}ms/{v[0]}" for k, v in sorted(wp[0].items()))
                print(f"[wprog] core {core} +{t1 - wp[3]:5.0f}s  {1e3 * t17 / n17:.1f} ms per 17-frame tile-chunk ({n17} calls) | {det}", flush=True)
                tp = getattr(be, "tprof", None)
                if tp is not None:
                    nc = sum(v[0] for v in wp[0].values())
                    print(f"[wsplit] core {core} +{t1 - wp[3]:5.0f}s per call: h2d {1e3*tp[0]/nc:.1f} ms, launch {1e3*tp[1]/nc:.1f} ms, wait+d2h {1e3*tp[2]/nc:.1f} ms", flush=True)
                    tp[0] = tp[1] = tp[2] = 0.0
            wp[0], wp[2] = {}, t1
        res_q.put(("res", keys, m.numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="nki", help="nki (TF32 Trainium encoder) | wide (windowed full-frame, large frames) | cpu (fp32 reference)")
    ap.add_argument("--cores", default="0-3", help="logical neuron cores (one chip = 4)")
    ap.add_argument("--data", default=os.environ.get("H3_DATA_240P", os.path.expanduser("~/data_240p/vae/240p")))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1, help="tile-chunks per device call")
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--mode", default="both", choices=["device", "e2e", "both"])
    ap.add_argument("--decoders", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tiling", action="store_true", help="NOT the official behaviour: encode full frames")
    ap.add_argument("--serial", action="store_true", help="latency test: one clip at a time (wait for its latent before feeding the next)")
    ap.add_argument("--then-serial", action="store_true", help="after the throughput modes, also run the serial per-clip latency test (pure device)")
    ap.add_argument("--out", default="")
    ap.add_argument("--save-latents", default="")
    ap.add_argument("--tile-filter", default="", help="experiment: only clips whose tile shape is THxTW")
    ap.add_argument("--shard", default="", help="i/n: take every n-th clip starting at i (node test: one bench per card)")
    ap.add_argument("--start-at", type=float, default=0.0, help="unix time at which the clock starts (sync several benches)")
    args = ap.parse_args()

    import torch
    import pipeline as P
    torch.set_num_threads(4)      # feeder/collector only does small tensor ops; the default (all vCPUs) thrashes when 16 benches share the host

    cores = parse_cores(args.cores)
    files = sorted(glob.glob(os.path.join(args.data, "*.mp4")))
    random.Random(args.seed).shuffle(files)          # heterogeneous clips in random order
    if args.limit:
        files = files[: args.limit]
    if args.shard:
        si, sn = (int(v) for v in args.shard.split("/"))
        files = files[si::sn]

    # tile-chunk shapes present in the data set (probe headers only)
    import cv2
    metas = []
    for f in files:
        cap = cv2.VideoCapture(f)
        metas.append((int(cap.get(4)), int(cap.get(3)), int(cap.get(7)))); cap.release()
    if os.environ.get("H3_HW_FILTER"):                 # experiment: only clips of one frame size HxW (optionally the first H3_HW_LIMIT of them)
        fh, fw = (int(v) for v in os.environ["H3_HW_FILTER"].split("x"))
        keep = [i for i, (h, w, _) in enumerate(metas) if (h, w) == (fh, fw)][: int(os.environ.get("H3_HW_LIMIT", "0")) or None]
        files, metas = [files[i] for i in keep], [metas[i] for i in keep]
    plans = {(h, w): P.make_plan(h, w, tiling=not args.no_tiling) for h, w, _ in metas}
    if args.tile_filter:                               # experiment: keep only clips whose tiles have this (th, tw)
        th, tw = (int(v) for v in args.tile_filter.split("x"))
        keep = [i for i, (h, w, _) in enumerate(metas) if (plans[(h, w)].th, plans[(h, w)].tw) == (th, tw)]
        files, metas = [files[i] for i in keep], [metas[i] for i in keep]
        plans = {(h, w): plans[(h, w)] for h, w, _ in metas}
    shapes = sorted({(t, pl.th, pl.tw) for pl in plans.values() for t in (P.CLIP_LENGTH, P.TAIL_FRAMES)})
    total_video_s = sum(n for _, _, n in metas) / FPS
    total_tc = sum((P.num_chunks(n) + 1) * plans[(h, w)].num_tiles for h, w, n in metas)
    print(f"[bench] {len(files)} clips, {total_video_s:.1f} video-s, {total_tc} tile-chunks, shapes={shapes}, cores={cores}, batch={args.batch}", flush=True)

    ctx = mp.get_context("spawn")
    task_q, res_q, ready_q = ctx.Queue(maxsize=4 * len(cores)), ctx.Queue(), ctx.Queue()
    workers = [ctx.Process(target=device_worker, args=(c, args, shapes, task_q, res_q, ready_q), daemon=True) for c in cores]
    t_start = time.time()
    for w in workers:
        w.start()
    warm = [ready_q.get() for _ in workers]
    t_warm = time.time() - t_start
    print(f"[bench] warm-up (compile/load NEFFs, excluded from throughput): {t_warm:.1f}s", flush=True)

    def run(mode):
        dec_in, dec_out = ctx.Queue(), ctx.Queue(maxsize=64)
        decs = [ctx.Process(target=decode_worker, args=(dec_in, dec_out), daemon=True) for _ in range(args.decoders)]
        for d in decs:
            d.start()
        for i, f in enumerate(files):
            dec_in.put((i, f))
        for _ in decs:
            dec_in.put(None)
        pre = None
        t_dec0 = time.time()
        if mode == "device":                                   # decode everything first; not on the clock
            pre = [dec_out.get() for _ in files]
        t_decode_all = time.time() - t_dec0

        pending = {}      # clip -> dict(plan, n, full[n][tiles], tail[tiles], left)
        buckets = {}      # (T, th, tw) -> list of (key, array)
        done_clips, lat_frames = 0, 0
        lats = []         # per clip: (seconds from "frames handed to the encoder" to "latent ready", clip video-seconds)
        sent = 0
        gen = torch.Generator().manual_seed(args.seed)
        saved = {}

        def flush(shape, force=False):
            nonlocal sent
            b = buckets.get(shape, [])
            while len(b) >= args.batch or (force and b):
                part, b[:] = b[: args.batch], b[args.batch:]
                task_q.put(([k for k, _ in part], np.stack([a for _, a in part])))
                sent += 1

        prog = dict(n=0, last_n=0, last_t=0.0)

        def handle_result():
            nonlocal done_clips, lat_frames
            msg = res_q.get()
            assert msg[0] == "res", msg
            _, keys, m = msg
            prog["n"] += len(keys)
            now = time.time()
            if prog["last_t"] == 0.0:
                prog["last_t"] = now
            elif now - prog["last_t"] >= 30:                  # throughput over time (thermal / power throttling shows up here)
                print(f"[prog] {mode} t={now - t0:6.0f}s done={prog['n']} tile-chunks, last {now - prog['last_t']:.0f}s: "
                      f"{(prog['n'] - prog['last_n']) / (now - prog['last_t']):.1f} tile-chunks/s", flush=True)
                prog["last_n"], prog["last_t"] = prog["n"], now
            for (clip, kind, c, t), mm in zip(keys, m):
                st = pending[clip]
                if kind == "f":
                    st["full"][c][t] = mm
                else:
                    st["tail"][t] = mm
                st["left"] -= 1
                if st["left"] == 0:
                    full = torch.from_numpy(np.stack([np.stack(ch) for ch in st["full"]]))
                    tail = torch.from_numpy(np.stack(st["tail"]))
                    moments = P.assemble(st["plan"], full, tail)
                    z = P.sample(moments, gen)
                    lat_frames += z.shape[1]
                    if args.save_latents:
                        saved[files[clip]] = moments
                    lats.append((time.time() - st["t_submit"], st["frames"] / FPS))
                    del pending[clip]
                    done_clips += 1
            return len(keys)

        while time.time() < args.start_at:
            time.sleep(0.05)
        t0 = time.time()
        outstanding = 0
        for i in range(len(files)):
            idx, frames = pre[i] if pre is not None else dec_out.get()
            plan = plans[frames.shape[1:3]]
            full, tail = P.cut_tile_chunks(frames, plan)
            n = full.shape[0]
            pending[idx] = dict(plan=plan, full=[[None] * plan.num_tiles for _ in range(n)], tail=[None] * plan.num_tiles,
                                left=(n + 1) * plan.num_tiles, t_submit=time.time(), frames=frames.shape[0])
            for c in range(n):
                for t in range(plan.num_tiles):
                    buckets.setdefault((P.CLIP_LENGTH, plan.th, plan.tw), []).append(((idx, "f", c, t), full[c, t]))
            for t in range(plan.num_tiles):
                buckets.setdefault((P.TAIL_FRAMES, plan.th, plan.tw), []).append(((idx, "t", 0, t), tail[t]))
            outstanding += (n + 1) * plan.num_tiles
            for shp in list(buckets):
                flush(shp, force=args.serial)
            while (outstanding if args.serial else not res_q.empty()):
                outstanding -= handle_result()
        for shp in list(buckets):
            flush(shp, force=True)
        while outstanding:
            outstanding -= handle_result()
        dt = time.time() - t0
        for d in decs:
            d.join(timeout=5)
        r = dict(mode=mode, t_start=t0, t_end=t0 + dt, wall_s=dt, clips=done_clips, video_s=total_video_s, tile_chunks=total_tc, device_calls=sent,
                 video_s_per_s=total_video_s / dt, clips_per_s=done_clips / dt, tile_chunks_per_s=total_tc / dt,
                 latent_frames=lat_frames, decode_all_s=t_decode_all if mode == "device" else None, serial=args.serial,
                 clip_latency_s=dict(mean=float(np.mean([a for a, _ in lats])), p50=float(np.percentile([a for a, _ in lats], 50)),
                                     p90=float(np.percentile([a for a, _ in lats], 90)), max=float(np.max([a for a, _ in lats])),
                                     mean_clip_video_s=float(np.mean([b for _, b in lats]))),
                 clip_latencies=[(round(a, 4), round(b, 3)) for a, b in lats])
        if args.save_latents:
            torch.save(saved, args.save_latents)
        return r

    results = []
    modes = (["device", "e2e"] if args.mode == "both" else [args.mode]) + (["serial"] if args.then_serial else [])
    for mode in modes:
        if mode == "serial":          # latency test on the already warm workers: pure device, one clip at a time
            args.serial, mode = True, "device"
        r = run(mode)
        results.append(r)
        chips = len(cores) / 4.0
        label = ("SERIAL latency run, " if args.serial else "") + "pure device encode (decode excluded)" if mode == "device" else "end-to-end (incl. CPU video decode)"
        print(f"[bench] {label}: {r['wall_s']:.1f}s wall | {r['video_s_per_s']:.2f} video-s/s on {len(cores)} cores "
              f"= {r['video_s_per_s']/chips:.2f} video-s/s/card | {r['clips_per_s']:.3f} clips/s | {r['tile_chunks_per_s']:.2f} tile-chunks/s"
              + (f" | (decode of all clips took {r['decode_all_s']:.1f}s with {args.decoders} procs)" if mode == "device" else ""), flush=True)
        cl = r["clip_latency_s"]
        print(f"[bench]   per-clip latency ({'serial, one clip at a time' if args.serial else 'under full load, incl. queueing'}): mean {cl['mean']:.3f}s "
              f"p50 {cl['p50']:.3f}s p90 {cl['p90']:.3f}s max {cl['max']:.3f}s (mean clip = {cl['mean_clip_video_s']:.2f} video-s)", flush=True)
        print(f"[bench]   node EXTRAPOLATION (x16 cards, not measured): {16*r['video_s_per_s']/chips:.1f} video-s/s/node, "
              f"{16*r['clips_per_s']/chips:.2f} clips/s/node", flush=True)
    for _ in workers:
        task_q.put(None)
    busy = []
    for _ in workers:
        msg = res_q.get()
        busy.append((msg[1], round(msg[2], 1), round(msg[3], 2)))
    print(f"[bench] per-core (core, device busy seconds over all modes, peak device memory GB): {sorted(busy)}", flush=True)
    if args.out:
        json.dump(dict(args=vars(args), warmup_s=t_warm, results=results, per_core=sorted(busy)), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
