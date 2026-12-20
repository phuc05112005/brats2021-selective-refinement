"""Training loop: optimizer *steps* (not micro-batches), AMP, gradient accumulation, periodic validation, best/last checkpoints, resume."""
import csv, json, time
from pathlib import Path
import numpy as np
import torch
from .constants import LR, WEIGHT_DECAY


def count_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def train(model, loss_fn, dataset, run_dir, max_steps, val_fn=None, val_every=1000, lr=LR, wd=WEIGHT_DECAY, grad_accum=1,
          amp=True, device="cuda", num_workers=2, seed=0, resume=True, log_every=50, clip_grad=None, select_key="mdice",
          model_forward=None):
    """val_fn(model)->dict with `select_key` (higher is better). model_forward(model,x)->{'coarse','final'} or logits; default handles both."""
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device if (torch.cuda.is_available() or device == "cpu") else "cpu")
    use_amp = bool(amp and device.type == "cuda")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, best, hist_path = 0, -1e9, run_dir / "training_log.csv"
    ck_last, ck_best = run_dir / "checkpoint_last.pth", run_dir / "checkpoint_best.pth"
    if resume and ck_last.exists():
        ck = torch.load(ck_last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best = ck["step"], ck["best"]
        print(f"[resume] step {step}")
    dl = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda",
                                     persistent_workers=num_workers > 0)
    fwd = model_forward or (lambda m, x: m(x))
    new = not hist_path.exists()
    f = open(hist_path, "a", newline=""); w = csv.writer(f)
    if new:
        w.writerow(["optimizer_step", "micro_batches", "loss", "lr", "elapsed_s", "peak_vram_gb", "val_" + select_key])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, micro, run_loss, run_n = time.time(), step * grad_accum, 0.0, 0
    it = iter(dl)
    model.train(); step_times = []
    while step < max_steps:
        ts = time.time(); opt.zero_grad(set_to_none=True); loss_acc = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            x, y = batch["image"].to(device, non_blocking=True), batch["seg"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = fwd(model, x)
                if isinstance(out, dict):
                    loss = loss_fn(out["coarse"], y) + (loss_fn(out["final"], y) if out["final"] is not out["coarse"] else 0.0)
                else:
                    loss = loss_fn(out, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward(); loss_acc += float(loss.detach()); micro += 1
        if clip_grad:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(opt); scaler.update(); step += 1
        if not np.isfinite(loss_acc):
            raise FloatingPointError(f"non-finite loss at step {step}")
        step_times.append(time.time() - ts); run_loss += loss_acc; run_n += 1
        val_val = ""
        if val_fn is not None and (step % val_every == 0 or step == max_steps):
            model.eval(); res = val_fn(model); model.train(); val_val = res[select_key]
            if val_val > best:
                best = val_val; torch.save({"model": model.state_dict(), "step": step, "val": res}, ck_best)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, ck_last)
        if step % log_every == 0 or val_val != "" or step == max_steps:
            vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else ""
            w.writerow([step, micro, run_loss / max(run_n, 1), lr, round(time.time() - t0, 1), vram, val_val]); f.flush(); run_loss, run_n = 0.0, 0
    f.close()
    if val_fn is None or not ck_best.exists():
        torch.save({"model": model.state_dict(), "step": step}, ck_best)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, ck_last)
    st = np.asarray(step_times)
    return {"optimizer_steps": step, "micro_batches": micro, "grad_accum": grad_accum, "runtime_s": time.time() - t0,
            "step_time_median_s": float(np.median(st)) if len(st) else None, "step_time_p90_s": float(np.percentile(st, 90)) if len(st) else None,
            "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else None,
            "best_val": best, "checkpoint_best": str(ck_best), "checkpoint_last": str(ck_last), "amp": use_amp}
