"""
cvt_candidate_segments.py

CVT-based generation of candidate catheter segments for the ClusterBox.
One catheter per insertion point, no branching: each catheter has
(num_decision_planes - 1) segments.

Plane 0 : ordinary CVT inside the valid region -> n insertion points.
Plane k+1: each catheter's landing point is a CVT generator confined to the
           rectangle reachable within the max x/y angles from its departure point.

Libraries: numpy, trimesh, scipy (cKDTree), shapely (>=2.0, already a trimesh dependency).
Reused from the existing code base: obb_planes, line_is_invalid, normalize,
Decision_Plane / Config_Catheter_Rotation.
"""
from typing import Dict, List, Tuple

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
from trimesh.collision import CollisionManager

from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import (
    obb_planes,
    line_is_invalid,
    normalize,
    find_colliding_pairs,
)
from brachyutils.geometry.catheter_utils.config_cathgen import (
    Config_Catheter_Rotation as _ConfigRotation,
    Decision_Plane,
)


# ----------------------------------------------------------------------------
# Plane geometry helpers
# ----------------------------------------------------------------------------
def _plane_basis(plane: Decision_Plane):
    """Return (origin, x_axis, y_axis, to_2D) for a decision plane.
    to_2D maps world coordinates to the plane's local frame (z ~ 0 on the plane)."""
    T = np.asarray(plane.transform, dtype=float)
    R = T[:3, :3]
    origin = np.asarray(plane.origin, dtype=float)
    x_ax, y_ax = R[:, 0], R[:, 1]
    to_2D = np.eye(4)
    to_2D[:3, :3] = R.T
    to_2D[:3, 3] = -R.T @ origin
    return origin, x_ax, y_ax, to_2D


def _target_region_2d(target_meshes, plane, origin, x_ax, y_ax, to_2D):
    """Cross-section of the targets on the plane (2D shapely geometry).
    Falls back to the 2D projection (silhouette) if no target crosses the plane."""
    n = normalize(plane.normal)
    polys = []
    for mesh in target_meshes:
        sec = mesh.section(plane_normal=n, plane_origin=origin)
        if sec is None:
            continue
        planar, _ = sec.to_planar(to_2D=to_2D, check=False)
        polys += list(planar.polygons_full)
    if polys:
        return unary_union(polys).buffer(0), "section"

    tris = []
    for mesh in target_meshes:
        rel = np.asarray(mesh.vertices) - origin
        xy = np.column_stack([rel @ x_ax, rel @ y_ax])[mesh.faces]  # (F,3,2)
        for t in xy:
            poly = Polygon(t)
            if poly.area > 1e-9:
                tris.append(poly)
    return unary_union(tris).buffer(0), "projection"


def _oar_section_polys(oar_meshes, plane, origin, to_2D, margin):
    """Union of OAR cross-sections on the plane, grown by the safety margin."""
    n = normalize(plane.normal)
    polys = []
    for mesh in oar_meshes:
        sec = mesh.section(plane_normal=n, plane_origin=origin)
        if sec is None:
            continue
        planar, _ = sec.to_planar(to_2D=to_2D, check=False)
        polys += list(planar.polygons_full)
    return unary_union(polys).buffer(margin) if polys else None


def _valid_mask(xy, region, oar_poly, oar_tree, origin, x_ax, y_ax, margin):
    """True where a 2D point is inside the target region, outside the (buffered)
    OAR cross-sections and farther than `margin` from every OAR vertex (3D)."""
    ok = shapely.contains_xy(region, xy[:, 0], xy[:, 1])
    if oar_poly is not None:
        ok &= ~shapely.contains_xy(oar_poly, xy[:, 0], xy[:, 1])
    if oar_tree is not None and ok.any():
        p3 = origin + xy[ok, 0:1] * x_ax + xy[ok, 1:2] * y_ax
        d, _ = oar_tree.query(p3, k=1)
        idx = np.where(ok)[0]
        ok[idx[d < margin]] = False
    return ok


def _plane_samples(plane, target_meshes, oar_meshes, oar_tree, margin, n_ref):
    """Dense uniform samples (2D, plane-local) of the valid, OAR-free region."""
    origin, x_ax, y_ax, to_2D = _plane_basis(plane)
    region, kind = _target_region_2d(target_meshes, plane, origin, x_ax, y_ax, to_2D)
    if region.is_empty:
        raise ValueError(f"Plane {plane.depth}: empty target region.")
    oar_poly = _oar_section_polys(oar_meshes, plane, origin, to_2D, margin)

    minx, miny, maxx, maxy = region.bounds
    h = max(np.sqrt(region.area / max(20 * n_ref, 5000)), 0.05)
    gx, gy = np.meshgrid(np.arange(minx, maxx, h), np.arange(miny, maxy, h))
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    ok = _valid_mask(cand, region, oar_poly, oar_tree, origin, x_ax, y_ax, margin)
    if not ok.any():
        raise ValueError(f"Plane {plane.depth}: no OAR-free area (region from {kind}).")
    return dict(origin=origin, x_ax=x_ax, y_ax=y_ax,
                samples=cand[ok], h=h, kind=kind)

def _max_catheters(plane_ctxs, spacing_mm):
    """Estimated number of points `spacing_mm` apart (hex packing) that fit on the
    tightest plane. Every catheter needs one point on each plane."""
    free_area = min(len(c["samples"]) * c["h"] ** 2 for c in plane_ctxs)
    return max(1, int(free_area / (0.866 * spacing_mm ** 2)))


# ----------------------------------------------------------------------------
# CVT (Lloyd) routines
# ----------------------------------------------------------------------------
def _cvt_lloyd(samples, n, init=None, iters=60, tol=1e-3, rng=None):
    """Unconstrained Lloyd's algorithm on dense uniform samples of the region."""
    rng = rng or np.random.default_rng(0)
    n = min(n, len(samples))
    gens = np.empty((0, 2)) if init is None else np.asarray(init)[:n]
    if len(gens) < n:
        extra = samples[rng.choice(len(samples), n - len(gens), replace=False)]
        gens = np.vstack([gens, extra])
    for _ in range(iters):
        _, lab = cKDTree(gens).query(samples)
        cnt = np.bincount(lab, minlength=n)
        new = np.column_stack([np.bincount(lab, samples[:, k], minlength=n)
                               for k in range(2)])
        empty = cnt == 0
        new[~empty] /= cnt[~empty, None]
        if empty.any():
            new[empty] = samples[rng.choice(len(samples), empty.sum())]
        shift = np.linalg.norm(new - gens, axis=1).max()
        gens = new
        if shift < tol:
            break
    return gens, samples


def _constrained_lloyd(samples, start, lo, hi, iters=60, tol=1e-3):
    """Lloyd's algorithm where generator i is confined to the box [lo[i], hi[i]]."""
    gens = np.clip(start, lo, hi)
    n = len(gens)
    for _ in range(iters):
        _, lab = cKDTree(gens).query(samples)
        cnt = np.bincount(lab, minlength=n)
        cen = np.column_stack([np.bincount(lab, samples[:, k], minlength=n)
                               for k in range(2)])
        has = cnt > 0
        cen[has] /= cnt[has, None]
        cen[~has] = gens[~has]
        new = np.clip(cen, lo, hi)
        shift = np.linalg.norm(new - gens, axis=1).max()
        gens = new
        if shift < tol:
            break
    return gens


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def generate_candidate_segments_cvt(
    mesh_dict: Dict[str, trimesh.Trimesh],
    insertion_point_spacing_mm: float,
    oar_danger_dist_mm: float,
    target_structure_names: List[str],
    num_physical_catheters: int,
    Config_Catheter_Rotation: _ConfigRotation = None,
    catheter_radius_mm: float = 1,
    cvt_iters: int = 60,
    max_snap_candidates: int = 50,
    drop_incomplete_chains: bool = False,
    seed: int = 0,
    context_out: Dict = None,
    **kwargs,
) -> Tuple[List, Dict]:
    """
    ### Purpose:
    - CVT version of generate_candidate_segments. One catheter per insertion
      point, no branching: n catheters, each with (num_planes - 1) segments.
    - Special case, bb_num_planes == 2 with angled catheters: 4 planes are
      generated and the second is discarded, giving planes 0, 1, 2. Plane 0 gets
      the ordinary CVT, plane 1 the constrained CVT, and each catheter is then
      extended in a straight line to plane 2. The catheter is ONE segment from
      plane 0 to plane 2; plane 1 is only used to place it and is not returned,
      so decision_plane_dict holds the 2 requested planes.

    ### Inputs:
    - Same as generate_candidate_segments, plus:
    - insertion_point_spacing_mm: also used as the minimum spacing between points on a plane.
    - num_physical_catheters: requested number of catheters (reduced if the region is too small).
    - cvt_iters: Lloyd iterations.
    - max_snap_candidates: alternative landing points tried when the CVT point is invalid.
    - drop_incomplete_chains: drop catheters that cannot reach the last plane.
    - context_out: optional dict, filled with what add_cvt_chain() needs to add
      catheters later (planes, meshes, OAR tree, margins, rotation config).
    - kwargs: bb_margin_mm, bb_box_rotation_deg, bb_num_planes.

    ### Outputs:
    - (digitization_pairs, decision_plane_dict); each plane's segment_lines is filled.
    """
    cfg = _ConfigRotation() if Config_Catheter_Rotation is None else Config_Catheter_Rotation
    if isinstance(cfg, dict):
        raise NotImplementedError("Per-insertion-point angle configs are not supported in CVT mode.")
    rng = np.random.default_rng(seed)

    # --- mesh selection and planes (same as the grid version) ---
    target_meshes = [mesh_dict[k] for k in target_structure_names if k in mesh_dict]
    cm = CollisionManager()
    for name, mesh in mesh_dict.items():
        if name not in target_structure_names:
            cm.add_object(name, mesh)
    meshes_4_planes = list(target_meshes)
    for tm in target_meshes:
        hit, names = cm.in_collision_single(tm, return_names=True)
        if hit:
            meshes_4_planes += [mesh_dict[n] for n in names]

    num_planes_generated = kwargs.get("bb_num_planes", 2)
    # Special case, 2 planes with angled catheters: generate 4 planes and drop the
    # second one -> planes 0, 1, 2. CVT on plane 0, constrained CVT on plane 1,
    # then each catheter is extended in a straight line to plane 2. The final
    # segment runs from plane 0 to plane 2.
    drop_2nd_plane = num_planes_generated == 2 and cfg.is_angled
    if drop_2nd_plane:
        num_planes_generated = 4

    plane_dict = obb_planes(
        meshes_4_planes,
        margin_mm=kwargs.get("bb_margin_mm", 10.0),
        box_rotation_deg=kwargs.get("bb_box_rotation_deg", 0),
        num_planes=num_planes_generated,
    )
    planes = list(plane_dict.values())
    if drop_2nd_plane:
        keys = list(plane_dict)
        planes = [planes[0], planes[2], planes[3]]          # planes 0, 1, 2
        # plane 1 only guides the CVT; return the first and last plane
        planes[2].depth = 1
        plane_dict = {keys[0]: planes[0], keys[1]: planes[2]}
        n_last = normalize(planes[2].normal)
        o_last = np.asarray(planes[2].origin, dtype=float)

    oar_meshes = [m for k, m in mesh_dict.items() if k not in target_structure_names]
    margin = max(oar_danger_dist_mm - catheter_radius_mm, 0.0)
    oar_tree = (cKDTree(np.vstack([m.vertices for m in oar_meshes]))
                if oar_meshes else None)
    # sample every plane up front: the tightest one limits the number of catheters
    plane_ctxs = [_plane_samples(p, target_meshes, oar_meshes, oar_tree,
                                 margin, num_physical_catheters) for p in planes]
    n_max = _max_catheters(plane_ctxs, insertion_point_spacing_mm)
    if context_out is not None:
        # `planes` is the list used for growing chains (the dropped plane is already gone)
        context_out.update(
            planes=planes, plane_samples=plane_ctxs, drop_2nd_plane=drop_2nd_plane, cfg=cfg,
            oar_meshes=oar_meshes, margin=margin,
        )
    if num_physical_catheters > n_max:
        print(f"Capacity is reached: requested {num_physical_catheters} catheters, "
              f"the box fits about {n_max}")

    # --- plane 0: ordinary CVT gives the insertion points ---
    ctx0 = plane_ctxs[0]
    n = min(num_physical_catheters, n_max, len(ctx0["samples"]))
    g0, _ = _cvt_lloyd(ctx0["samples"], n, iters=cvt_iters, rng=rng)
    _, nn = cKDTree(ctx0["samples"]).query(g0)       # snap onto valid samples
    g0 = ctx0["samples"][nn]
    pts0 = ctx0["origin"] + g0[:, 0:1] * ctx0["x_ax"] + g0[:, 1:2] * ctx0["y_ax"]
    print(f"Plane 0: {n} CVT insertion points (region from {ctx0['kind']})")
    chains = [[p] for p in pts0]
    alive = np.ones(n, dtype=bool)

    # --- deeper planes: one constrained-CVT landing point per catheter ---
    # in the special case only plane 1 gets a CVT; plane 2 is reached by extension
    num_cvt_steps = 1 if drop_2nd_plane else len(planes) - 1
    for k in range(num_cvt_steps):
        pl, nxt = planes[k], planes[k + 1]
        ctx = plane_ctxs[k + 1]
        o, xa, ya, S = ctx["origin"], ctx["x_ax"], ctx["y_ax"], ctx["samples"]

        dz = abs(np.dot(np.asarray(nxt.origin) - np.asarray(pl.origin),
                        normalize(pl.normal)))
        hw = np.array([dz * np.tan(np.radians(cfg.x_angle_max)),   # along plane x
                       dz * np.tan(np.radians(cfg.y_angle_max))])  # along plane y

        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        dep = np.array([chains[i][-1] for i in idx])
        c2d = np.column_stack([(dep - o) @ xa, (dep - o) @ ya])
        lo, hi = c2d - hw, c2d + hw
        gens = _constrained_lloyd(S, c2d.copy(), lo, hi, iters=cvt_iters)

        taken, taken_ext = [], []
        for r, i in enumerate(idx):
            in_box = np.all((S >= lo[r] - ctx["h"]) & (S <= hi[r] + ctx["h"]), axis=1)
            cand = S[in_box]
            if len(cand) == 0:
                alive[i] = False
                continue
            order = np.argsort(np.linalg.norm(cand - gens[r], axis=1))
            chosen, p2 = None, None
            for c in cand[order[:max_snap_candidates]]:
                p1 = o + c[0] * xa + c[1] * ya
                if taken and np.min(np.linalg.norm(np.array(taken) - p1, axis=1)) \
                        < insertion_point_spacing_mm:
                    continue
                if drop_2nd_plane:
                    # extend the line plane 0 -> plane 1 straight to plane 2;
                    # the whole segment plane 0 -> plane 2 must be valid
                    p0 = chains[i][-1]
                    d = p1 - p0
                    den = d @ n_last
                    if abs(den) < 1e-9:
                        continue
                    p2 = p0 + d * (((o_last - p0) @ n_last) / den)
                    if taken_ext and np.min(np.linalg.norm(np.array(taken_ext) - p2, axis=1)) \
                            < insertion_point_spacing_mm:
                        continue
                    if line_is_invalid(p0, p2, oar_meshes, margin, 0, []):
                        continue
                # depth=0 skips the parent check; chaining holds by construction
                elif line_is_invalid(chains[i][-1], p1, oar_meshes, margin, 0, []):
                    continue
                chosen = p1
                break
            if chosen is None:
                alive[i] = False
            else:
                chains[i].append(chosen)
                taken.append(chosen)
                if drop_2nd_plane:
                    chains[i].append(p2)
                    taken_ext.append(p2)
        print(f"Plane {k + 1}: {alive.sum()}/{n} catheters still alive")
        if drop_2nd_plane:
            print(f"Plane {k + 2}: {alive.sum()}/{n} catheters extended in a straight line")

    # --- assemble per-plane segment_lines in chain order ---
    if drop_2nd_plane:
        # one segment per catheter: plane 0 -> plane 2 (drop the plane 1 point)
        chains = [[c[0], c[2]] if len(c) == 3 else c[:1] for c in chains]
        planes = list(plane_dict.values())
    n_planes = len(planes)
    keep = ([c for c in chains if len(c) == n_planes] if drop_incomplete_chains
            else [c for c in chains if len(c) > 1])
    digitization_pairs = []
    for k, pl in enumerate(planes[:-1]):
        lines = [(c[k], c[k + 1]) for c in keep if len(c) > k + 1]
        pl.segment_lines = lines
        digitization_pairs += lines
    print(f"Catheters: requested {n} | kept {len(keep)} | segments {len(digitization_pairs)}")
    return digitization_pairs, plane_dict


# ----------------------------------------------------------------------------
# Incremental insertion: add one chain next to the existing ones
# ----------------------------------------------------------------------------
def _to_world(xy, ctx):
    return ctx["origin"] + xy[:, 0:1] * ctx["x_ax"] + xy[:, 1:2] * ctx["y_ax"]


def _to_local(pts, ctx):
    rel = np.asarray(pts, dtype=float) - ctx["origin"]
    return np.column_stack([rel @ ctx["x_ax"], rel @ ctx["y_ax"]])


def _min_dist(points, others):
    """Distance from each point to its nearest point in `others` (inf if none)."""
    if len(others) == 0:
        return np.full(len(points), np.inf)
    d, _ = cKDTree(np.asarray(others, dtype=float)).query(points, k=1)
    return d


def _hits_existing(new_pieces, existing_chains, danger_mm):
    """True if any new straight piece comes within danger_mm of an existing chain."""
    existing_pieces = [(a, b) for chain in existing_chains
                       for a, b in zip(chain[:-1], chain[1:])]
    if not existing_pieces or not new_pieces:
        return False
    pieces = list(new_pieces) + existing_pieces
    starts = np.array([a for a, _ in pieces], dtype=float)
    ends = np.array([b for _, b in pieces], dtype=float)
    pairs = find_colliding_pairs(starts, ends, danger_mm)[0]
    n_new = len(new_pieces)
    return bool(np.any((pairs[:, 0] < n_new) != (pairs[:, 1] < n_new)))


def add_cvt_chain(
    ctx: Dict,
    existing_chains: List,
    insertion_point_spacing_mm: float,
    segment_collision_margin_mm: float,
    cvt_iters: int = 60,
    max_snap_candidates: int = 50,
    seed: int = 0,
) -> np.ndarray | None:
    """
    ### Purpose:
    - Find one new catheter chain that fits in the space left by `existing_chains`.

    ### Method:
    1. On plane 0, drop samples within `insertion_point_spacing_mm` of existing insertion
       points. n_max = free area / hex cell area. If n_max < 1 there is no space.
    2. Run CVT with n_max generators on the free samples. Try the generators from the
       one farthest from existing insertion points, and grow a chain from each.
    3. Grow the chain plane by plane with the same constrained CVT as the batch generator.
       A landing point must keep its spacing from existing landing points, must be free
       of OAR (line_is_invalid) and must not come within the collision margin of an existing chain.

    ### Inputs:
    - ctx: the dict filled by generate_candidate_segments_cvt(context_out=...).
    - existing_chains: list of (k, 3) point arrays, each from insertion point to landing.

    ### Outputs:
    - The new chain as a (k, 3) array, or None if no space or no valid chain was found.
    """
    planes = ctx["planes"]
    drop_2nd_plane = ctx["drop_2nd_plane"]
    cfg = ctx["cfg"]
    oar_meshes, margin = ctx["oar_meshes"], ctx["margin"]
    plane_samples = ctx["plane_samples"]
    spacing = insertion_point_spacing_mm
    existing = [np.asarray(c, dtype=float) for c in existing_chains]
    existing_insertions = np.array([c[0] for c in existing]).reshape(-1, 3)
    rng = np.random.default_rng(seed)

    # --- plane 0: free samples and room for more ---
    c0 = plane_samples[0]
    S0, h0 = c0["samples"], c0["h"]
    free0 = S0[_min_dist(_to_world(S0, c0), existing_insertions) >= spacing]
    if len(free0) == 0:
        return None
    n_max = int(len(free0) * h0 ** 2 / (0.866 * spacing ** 2))
    if n_max < 1:
        return None
    gens, _ = _cvt_lloyd(free0, n_max, iters=cvt_iters, rng=rng)
    _, nn = cKDTree(free0).query(gens)
    sites = free0[nn]
    clearance = _min_dist(_to_world(sites, c0), existing_insertions)
    sites = sites[np.argsort(-clearance)]

    if drop_2nd_plane:
        n_last = normalize(planes[-1].normal)
        o_last = np.asarray(planes[-1].origin, dtype=float)

    def grow(p_start):
        pts = [p_start]
        num_steps = 1 if drop_2nd_plane else len(planes) - 1
        for k in range(num_steps):
            pl, nxt = planes[k], planes[k + 1]
            ck = plane_samples[k + 1]
            o, xa, ya, S, h = ck["origin"], ck["x_ax"], ck["y_ax"], ck["samples"], ck["h"]
            # Spacing on plane k+1 against existing landings. In the angled 2-plane case
            # the plane-1 points are not stored, so only the plane-2 landing (p2) is checked.
            if drop_2nd_plane:
                existing_landings = np.array([c[-1] for c in existing]).reshape(-1, 3)
            else:
                existing_landings = np.array([c[k + 1] for c in existing if len(c) > k + 1]).reshape(-1, 3)
                keep = _min_dist(_to_world(S, ck), existing_landings) >= spacing
                S = S[keep]
            if len(S) == 0:
                return None

            dz = abs(np.dot(np.asarray(nxt.origin, dtype=float) - np.asarray(pl.origin, dtype=float),
                            normalize(pl.normal)))
            hw = np.array([dz * np.tan(np.radians(cfg.x_angle_max)),
                           dz * np.tan(np.radians(cfg.y_angle_max))])
            dep = _to_local(pts[-1][None], ck)[0]
            lo, hi = dep - hw, dep + hw
            gen = _constrained_lloyd(S, dep[None].copy(), lo[None], hi[None], iters=cvt_iters)[0]

            in_box = np.all((S >= lo - h) & (S <= hi + h), axis=1)
            cand = S[in_box]
            if len(cand) == 0:
                return None
            order = np.argsort(np.linalg.norm(cand - gen, axis=1))
            chosen = None
            for c in cand[order[:max_snap_candidates]]:
                p1 = _to_world(c[None], ck)[0]
                if drop_2nd_plane:
                    d = p1 - pts[-1]
                    den = d @ n_last
                    if abs(den) < 1e-9:
                        continue
                    p2 = pts[-1] + d * (((o_last - pts[-1]) @ n_last) / den)
                    if _min_dist(p2[None], existing_landings)[0] < spacing:
                        continue
                    if line_is_invalid(pts[-1], p2, oar_meshes, margin, 0, []):
                        continue
                    if _hits_existing([(pts[-1], p2)], existing, segment_collision_margin_mm):
                        continue
                    chosen = p2
                    break
                if _min_dist(p1[None], existing_landings)[0] < spacing:
                    continue
                if line_is_invalid(pts[-1], p1, oar_meshes, margin, 0, []):
                    continue
                if _hits_existing([(pts[-1], p1)], existing, segment_collision_margin_mm):
                    continue
                chosen = p1
                break
            if chosen is None:
                return None
            pts.append(chosen)
        return np.array(pts)

    for p_start in _to_world(sites, c0):
        chain = grow(p_start)
        if chain is not None:
            return chain
    return None