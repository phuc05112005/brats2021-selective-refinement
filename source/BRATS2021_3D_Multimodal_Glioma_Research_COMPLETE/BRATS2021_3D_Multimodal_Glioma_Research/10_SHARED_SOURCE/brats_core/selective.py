"""Selective refinement on non-overlapping 32^3 core cubes with an 8-voxel halo (design 3.3.5).
Only the CNN refiner runs on selected cubes. If the refiner is a dense gate, report voxel-change rate, not FLOP savings."""
import numpy as np
import torch

CUBE, HALO = 32, 8


def cube_grid(shape, cube=CUBE):
    return [(x, y, z) for x in range(0, shape[0], cube) for y in range(0, shape[1], cube) for z in range(0, shape[2], cube)]


def brain_cubes(brain_mask, cube=CUBE, min_brain_frac=0.0):
    """Cubes that contain brain voxels (budgets are expressed as % of these cubes)."""
    out = []
    for c in cube_grid(brain_mask.shape, cube):
        sl = tuple(slice(a, min(a + cube, n)) for a, n in zip(c, brain_mask.shape))
        if brain_mask[sl].mean() > min_brain_frac and brain_mask[sl].any():
            out.append(c)
    return out


def score_cubes(score_map, cubes, cube=CUBE, how="mean", top_frac=0.10):
    """how='mean' | 'top10' (mean of the top-10% voxel scores inside the cube)."""
    sc = []
    for c in cubes:
        sl = tuple(slice(a, min(a + cube, n)) for a, n in zip(c, score_map.shape))
        v = np.asarray(score_map[sl]).ravel()
        if how == "mean":
            sc.append(float(v.mean()))
        else:
            k = max(int(np.ceil(top_frac * len(v))), 1); sc.append(float(np.partition(v, -k)[-k:].mean()))
    return np.asarray(sc)


def select_top_budget(scores, budget_frac, rng=None):
    """Indices of the top `budget_frac` cubes. rng given -> random policy (independent seed)."""
    k = max(int(round(budget_frac * len(scores))), 1) if budget_frac > 0 else 0
    if rng is not None:
        return np.sort(rng.choice(len(scores), size=k, replace=False))
    return np.sort(np.argsort(-scores, kind="stable")[:k])


def _win(c, cube, halo, shape):
    lo = [max(a - halo, 0) for a in c]; hi = [min(a + cube + halo, n) for a, n in zip(c, shape)]
    core_lo = [a - l for a, l in zip(c, lo)]; core_hi = [min(a + cube, n) - l for a, n, l in zip(c, shape, lo)]
    return lo, hi, core_lo, core_hi


@torch.no_grad()
def refine_selected(z0, refiner_input, refiner, G, selected_cubes, cube=CUBE, halo=HALO):
    """z0 (1,4,X,Y,Z) coarse logits; refiner_input (1,Cin,X,Y,Z) = [fused MRI, q, U, G]; G (1,1,X,Y,Z).
    Runs `refiner` ONLY on (core+halo) windows of selected cubes; writes back the core.
    Returns final logits and bookkeeping (n cubes, voxel fraction processed incl. halo, voxel change rate)."""
    shape = z0.shape[2:]
    final = z0.clone(); processed = 0
    for c in selected_cubes:
        lo, hi, clo, chi = _win(c, cube, halo, shape)
        sl = (slice(None), slice(None)) + tuple(slice(l, h) for l, h in zip(lo, hi))
        res = refiner(refiner_input[sl])
        core = (slice(None), slice(None)) + tuple(slice(a, b) for a, b in zip(clo, chi))
        dst = (slice(None), slice(None)) + tuple(slice(l + a, l + b) for l, a, b in zip(lo, clo, chi))
        final[dst] = z0[dst] + G[(slice(None), slice(None)) + dst[2:]] * res[core]
        processed += int(np.prod([h - l for l, h in zip(lo, hi)]))
    changed = float((final.argmax(1) != z0.argmax(1)).float().mean().item())
    return final, {"n_cubes_refined": len(selected_cubes), "voxel_fraction_processed_with_halo": processed / float(np.prod(shape)),
                   "voxel_change_rate": changed}


def ORACLE_gain_scores(pred_before, pred_after_dense, gt, cubes, cube=CUBE, allow_oracle=False):
    """Oracle-gain reference: error_before - error_after per cube, using the ground truth. Upper bound for analysis only."""
    if not allow_oracle:
        raise PermissionError("ORACLE_gain_scores uses ground truth (analysis only). Pass allow_oracle=True explicitly.")
    g = []
    for c in cubes:
        sl = tuple(slice(a, min(a + cube, n)) for a, n in zip(c, gt.shape))
        g.append(float((pred_before[sl] != gt[sl]).sum() - (pred_after_dense[sl] != gt[sl]).sum()))
    return np.asarray(g)
