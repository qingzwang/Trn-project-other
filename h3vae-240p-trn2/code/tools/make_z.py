"""moments (48, T', h, w) = [mean | logvar]  ->  sampled latent z (24, T', h, w) exactly as it was fed to the decoder.
usage: python make_z.py <moments_dir> <z_dir> [res=240]"""
import sys, os, glob, hashlib, torch
src, dst = sys.argv[1], sys.argv[2]; res = sys.argv[3] if len(sys.argv) > 3 else "240"
os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(f"{src}/*.pt")):
    cid = os.path.basename(f)[:-3]
    m = torch.load(f).float(); mean, logvar = m[:24], m[24:]
    g = torch.Generator().manual_seed(int(hashlib.sha256(f"{cid}.{res}".encode()).hexdigest()[:8], 16))     # per-clip seed
    z = mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * torch.randn(mean.shape, generator=g)           # DiagonalGaussianDistribution.sample()
    torch.save(z, f"{dst}/{cid}.pt")
    print(cid, tuple(m.shape), "->", tuple(z.shape), flush=True)
