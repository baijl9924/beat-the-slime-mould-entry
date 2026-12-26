"""Beat the slime mould entry (v3): generalizing Steiner 2EC railway + close-enough Steiner coverage.

Deterministic, city-agnostic, single recipe for all cities. No stored networks, no city names,
no internet, pure numpy/scipy/networkx.

Pipeline:
1. Build candidate 2-edge-connected (2EC) peak-connecting backbones (zero bridges -> cut_off_share = 0.0):
   - Candidate A: Exact minimum-weight 2EC spanning subgraph via HiGHS MILP (lazy cut callbacks),
     planarized at crossings, augmented with greedy detour-reducing chords, pruned to detour_target.
   - Candidate B: Greedy Euclidean t-spanner (t in {2.2, 2.6}), bridge-augmented via node-node edges
     or T-junction Steiner projections, planarized at crossings, pruned to detour_target.
   Pick shortest valid 2EC candidate meeting mean_detour <= detour_target.
2. Steiner-Fermat contraction on the backbone:
   - Iteratively replace sharp angles (deg >= 3 nodes) with Fermat-Torricelli junction points
     and apply gentle Weiszfeld smoothing, accepting only moves that strictly reduce total length
     while preserving 2EC (0 peak bridges) and detour <= detour_target (plus optional edge re-prune).
3. Close-enough corridor bending on the backbone:
   - Insert midpoints shifted perpendicularly toward dense uncovered clusters on long edges when
     marginal pop-per-added-km is high and detour <= detour_target is maintained.
4. Close-enough Steiner feeder branches (dead-end trees hold 0 peaks, so cut_off_share stays 0.0):
   - Greedily connect dense uncovered disk-center waypoints (0.5 km grid + disk-grazing cell tips
     stopping 0.94 km short) maximizing uncovered_pop / added_length.
   - Post-optimize the spur tree:
     (a) Apply Fermat-Torricelli Steiner junctions where two feeder edges fork sharply from one node.
     (b) Binary-search shrink every non-peak leaf tip back along its parent edge while keeping all
         covered cells within 0.97 km of the network.
     (c) Prune lowest-value redundant non-peak leaves while staying strictly >= target_cov.
"""
import json
import math
import sys
import numpy as np
import networkx as nx
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix, vstack
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

COVER_R = 0.96          # safety margin inside check.py's 1.00 km (sampling step <= 0.05 km)
SHRINK_R = 0.97         # slightly tighter than 1.00 km when shrinking/pruning
CLIP_XY = 30.0          # box bound (check.py allows 30.5)
DETOUR_TARGET = 1.298   # safely below real railways across diverse city geometries
TARGET_COV = 0.765      # universal high coverage target with safety buffer


def seg_dist_points(a, b, X):
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-12:
        return np.hypot(X[:, 0] - a[0], X[:, 1] - a[1])
    t = np.clip(((X[:, 0] - a[0]) * ab[0] + (X[:, 1] - a[1]) * ab[1]) / l2, 0.0, 1.0)
    return np.hypot(X[:, 0] - (a[0] + t * ab[0]), X[:, 1] - (a[1] + t * ab[1]))


def project_point_to_seg(p, a, b):
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-12:
        return a.copy(), 0.0, float(np.hypot(*(p - a)))
    t = float(np.clip(np.dot(p - a, ab) / l2, 0.0, 1.0))
    proj = a + t * ab
    return proj, t, float(np.hypot(*(p - proj)))


def seg_intersect(a, b, c, d):
    r = b - a
    s = d - c
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-10:
        return None
    qp = c - a
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    if 1e-5 < t < 1.0 - 1e-5 and 1e-5 < u < 1.0 - 1e-5:
        return a + t * r
    return None


def fermat_point(p0, p1, p2, iters=18):
    sp = (p0 + p1 + p2) / 3.0
    for _ in range(iters):
        d0 = max(float(np.hypot(*(p0 - sp))), 1e-4)
        d1 = max(float(np.hypot(*(p1 - sp))), 1e-4)
        d2 = max(float(np.hypot(*(p2 - sp))), 1e-4)
        w0, w1, w2 = 1.0 / d0, 1.0 / d1, 1.0 / d2
        sp = (w0 * p0 + w1 * p1 + w2 * p2) / (w0 + w1 + w2)
    return np.clip(sp, -CLIP_XY, CLIP_XY)


def planarize(pts, edges):
    pts = [np.array(p, float) for p in pts]
    elist = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    for _ in range(4):
        splits = {i: [] for i in range(len(elist))}
        found = False
        for i in range(len(elist)):
            u, v = elist[i]
            a, b = pts[u], pts[v]
            minx1, maxx1 = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
            miny1, maxy1 = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
            for j in range(i + 1, len(elist)):
                w, z = elist[j]
                if u == w or u == z or v == w or v == z:
                    continue
                c, d = pts[w], pts[z]
                if maxx1 < min(c[0], d[0]) or max(c[0], d[0]) < minx1:
                    continue
                if maxy1 < min(c[1], d[1]) or max(c[1], d[1]) < miny1:
                    continue
                ip = seg_intersect(a, b, c, d)
                if ip is not None:
                    nid = len(pts)
                    pts.append(np.clip(ip, -CLIP_XY, CLIP_XY))
                    l2i = max(float(np.dot(b - a, b - a)), 1e-12)
                    l2j = max(float(np.dot(d - c, d - c)), 1e-12)
                    splits[i].append((float(np.dot(ip - a, b - a) / l2i), nid))
                    splits[j].append((float(np.dot(ip - c, d - c) / l2j), nid))
                    found = True
        if not found:
            break
        ne = set()
        for i, (u, v) in enumerate(elist):
            if not splits[i]:
                ne.add((min(u, v), max(u, v)))
            else:
                chain = [u] + [nid for _, nid in sorted(splits[i])] + [v]
                for k in range(len(chain) - 1):
                    x, y = chain[k], chain[k + 1]
                    if x != y:
                        ne.add((min(x, y), max(x, y)))
        elist = sorted(ne)
    G = nx.Graph()
    for i in range(len(pts)):
        G.add_node(i)
    for u, v in elist:
        d = float(np.hypot(*(pts[u] - pts[v])))
        if d > 1e-7:
            G.add_edge(u, v, km=d)
    return pts, G


def compact_graph(pts, G, n_peaks):
    used = sorted(set(range(n_peaks)) | {u for u in G if G.degree(u) > 0})
    remap = {old: new for new, old in enumerate(used)}
    npts = [pts[old].copy() for old in used]
    nG = nx.Graph()
    for i in range(len(npts)):
        nG.add_node(i)
    for u, v in G.edges:
        if u in remap and v in remap:
            ru, rv = remap[u], remap[v]
            if ru != rv:
                nG.add_edge(ru, rv, km=float(np.hypot(*(npts[ru] - npts[rv]))))
    return npts, nG


def peak_bridge_km(G, n_peaks):
    br = list(nx.bridges(G))
    if not br:
        return 0.0
    H = G.copy()
    H.remove_edges_from(br)
    part = {u: cid for cid, c in enumerate(nx.connected_components(H)) for u in c}
    held = {}
    for i in range(n_peaks):
        held[part[i]] = held.get(part[i], 0) + 1
    T = nx.Graph()
    T.add_nodes_from(set(part.values()))
    for u, v in br:
        T.add_edge(part[u], part[v], km=G[u][v]["km"])
    low = 0.0
    root = part[0]
    par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
    below = {}
    for u in nx.dfs_postorder_nodes(T, root):
        below[u] = below.get(u, 0) + held.get(u, 0)
        if u in par:
            below[par[u]] = below.get(par[u], 0) + below[u]
            if 0 < below[u] < n_peaks:
                low += T[u][par[u]]["km"]
    return low


def peak_detour_matrix(G, n_peaks, D_pp):
    dm = np.empty((n_peaks, n_peaks), float)
    for i in range(n_peaks):
        dl = nx.single_source_dijkstra_path_length(G, i, weight="km")
        for j in range(n_peaks):
            dm[i, j] = dl[j]
    iu = np.triu_indices(n_peaks, 1)
    md = float((dm[iu] / D_pp[iu]).mean())
    L = sum(d["km"] for _, _, d in G.edges(data=True))
    return md, L, dm


def augment_to_2ec_with_tjunctions(pts, G, n_peaks):
    pts = [p.copy() for p in pts]
    G = G.copy()
    for _ in range(n_peaks * 2 + 10):
        br = list(nx.bridges(G))
        if not br:
            break
        H = G.copy()
        H.remove_edges_from(br)
        comp = {u: cid for cid, c in enumerate(nx.connected_components(H)) for u in c}
        held = {}
        for i in range(n_peaks):
            held[comp[i]] = held.get(comp[i], 0) + 1
        T = nx.Graph()
        for u, v in br:
            T.add_edge(comp[u], comp[v], w=G[u][v]["km"])
        peak_comps = {c for c, cnt in held.items() if cnt > 0}
        if len(peak_comps) <= 1:
            break
        root = next(iter(peak_comps))
        par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
        below = {}
        for u in nx.dfs_postorder_nodes(T, root):
            below[u] = below.get(u, 0) + held.get(u, 0)
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
        active_edges = [(u, v) for u, v in br if 0 < min(below.get(comp[u], 0), below.get(comp[v], 0)) < n_peaks]
        if not active_edges:
            break
        AT = nx.Graph()
        for u, v in active_edges:
            AT.add_edge(comp[u], comp[v], w=G[u][v]["km"])
        leaves = {c for c in AT if AT.degree(c) == 1}
        t_dist = dict(nx.all_pairs_dijkstra_path_length(AT, weight="w"))
        nodes_all = list(G.nodes)
        leaf_nodes = [u for u in nodes_all if comp[u] in leaves]
        edges_cur = list(G.edges)
        best_sc = -1.0
        best_act = None
        for u in leaf_nodes:
            cu = comp[u]
            pu = pts[u]
            for v in nodes_all:
                cv = comp[v]
                if cv == cu or cv not in AT or G.has_edge(u, v):
                    continue
                d_uv = float(np.hypot(*(pu - pts[v])))
                if d_uv < 1e-6:
                    continue
                sc = (t_dist[cu][cv] / d_uv) * (1.2 if cv in leaves else 1.0)
                if sc > best_sc:
                    best_sc = sc
                    best_act = ("edge", u, v)
            for a, b in edges_cur:
                ca, cb = comp[a], comp[b]
                if ca == cu or cb == cu or ca != cb or ca not in AT:
                    continue
                proj, t, d_pe = project_point_to_seg(pu, pts[a], pts[b])
                if t < 0.06 or t > 0.94 or d_pe < 0.12:
                    continue
                sc = (t_dist[cu][ca] / d_pe) * 1.05
                if sc > best_sc:
                    best_sc = sc
                    best_act = ("split", u, a, b, proj)
        if best_act is None:
            break
        if best_act[0] == "edge":
            _, u, v = best_act
            G.add_edge(u, v, km=float(np.hypot(*(pts[u] - pts[v]))))
        else:
            _, u, a, b, proj = best_act
            nid = len(pts)
            pts.append(np.clip(proj, -CLIP_XY, CLIP_XY))
            G.add_node(nid)
            G.remove_edge(a, b)
            G.add_edge(a, nid, km=float(np.hypot(*(pts[a] - pts[nid]))))
            G.add_edge(nid, b, km=float(np.hypot(*(pts[nid] - pts[b]))))
            G.add_edge(u, nid, km=float(np.hypot(*(pts[u] - pts[nid]))))
    return pts, G


def weiszfeld_steiner(pts, G, n_peaks, iters=16):
    pts = [p.copy() for p in pts]
    for _ in range(iters):
        for u in range(n_peaks, len(pts)):
            nbs = list(G.neighbors(u))
            if len(nbs) < 3:
                continue
            num = np.zeros(2)
            den = 0.0
            for v in nbs:
                d = float(np.hypot(*(pts[v] - pts[u])))
                w = 1.0 / max(d, 1e-4)
                num += w * pts[v]
                den += w
            pts[u] = np.clip(num / den, -CLIP_XY, CLIP_XY)
    for u, v in G.edges:
        G[u][v]["km"] = float(np.hypot(*(pts[u] - pts[v])))
    return pts


def steiner_fermat_backbone(pts, G, n_peaks, D, detour_target, rounds=4):
    """Insert Fermat-Torricelli Steiner junctions on sharp degree>=3 forks while keeping 2EC and detour."""
    pts = [p.copy() for p in pts]
    G = G.copy()
    for _ in range(rounds):
        improved = False
        for u in list(G.nodes):
            nbs = list(G.neighbors(u))
            if len(nbs) < 3:
                continue
            pu = pts[u]
            best_save = 0.08
            best_pair = None
            best_sp = None
            for i in range(len(nbs)):
                for j in range(i + 1, len(nbs)):
                    v, w = nbs[i], nbs[j]
                    a, b = pts[v] - pu, pts[w] - pu
                    la, lb = float(np.hypot(*a)), float(np.hypot(*b))
                    if la < 0.7 or lb < 0.7:
                        continue
                    cos_t = float(np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0))
                    if cos_t < -0.25:
                        continue
                    sp = fermat_point(pu, pts[v], pts[w])
                    if float(np.hypot(*(sp - pu))) < 0.25:
                        continue
                    new_len = float(np.hypot(*(sp - pu)) + np.hypot(*(sp - pts[v])) + np.hypot(*(sp - pts[w])))
                    save = (la + lb) - new_len
                    if save > best_save:
                        best_save = save
                        best_pair = (v, w)
                        best_sp = sp
            if best_pair is not None:
                v, w = best_pair
                nid = len(pts)
                G.remove_edge(u, v)
                G.remove_edge(u, w)
                G.add_node(nid)
                G.add_edge(u, nid, km=float(np.hypot(*(pu - best_sp))))
                G.add_edge(nid, v, km=float(np.hypot(*(best_sp - pts[v]))))
                G.add_edge(nid, w, km=float(np.hypot(*(best_sp - pts[w]))))
                ok = peak_bridge_km(G, n_peaks) <= 1e-6
                if ok:
                    md2, _, _ = peak_detour_matrix(G, n_peaks, D)
                    ok = md2 <= detour_target
                if ok:
                    pts.append(best_sp)
                    improved = True
                else:
                    G.remove_edge(u, nid)
                    G.remove_edge(nid, v)
                    G.remove_edge(nid, w)
                    G.remove_node(nid)
                    G.add_edge(u, v, km=float(np.hypot(*(pu - pts[v]))))
                    G.add_edge(u, w, km=float(np.hypot(*(pu - pts[w]))))
        # Apply Weiszfeld contraction on Steiner nodes if valid
        pts2 = weiszfeld_steiner(pts, G.copy(), n_peaks, 12)
        G2 = G.copy()
        for a, b in G2.edges:
            G2[a][b]["km"] = float(np.hypot(*(pts2[a] - pts2[b])))
        md2, L2, _ = peak_detour_matrix(G2, n_peaks, D)
        L1 = sum(d["km"] for _, _, d in G.edges(data=True))
        if L2 < L1 and md2 <= detour_target and peak_bridge_km(G2, n_peaks) <= 1e-6:
            pts, G = pts2, G2
            improved = True
        if not improved:
            break
    # Final check: if Steiner pushed detour slightly above detour_target, add cheapest repair chord
    md, L, dm = peak_detour_matrix(G, n_peaks, D)
    iu = np.triu_indices(n_peaks, 1)
    while md > detour_target:
        cur_det = dm / np.where(D > 0, D, 1.0)
        cands = sorted(
            (((cur_det[i, j] - 1.0) / (D[i, j] + 1.5), i, j)
             for i in range(n_peaks) for j in range(i + 1, n_peaks)
             if not G.has_edge(i, j) and cur_det[i, j] > 1.25),
            reverse=True,
        )
        best_e, best_r = None, 0.0
        for _, u, v in cands[:80]:
            w = float(D[u, v])
            du, dv = dm[u], dm[v]
            newd = np.minimum(du[:, None] + w + dv[None, :], dv[:, None] + w + du[None, :])
            gain = float((np.maximum(0.0, dm[iu] - newd[iu]) / D[iu]).mean())
            if gain / w > best_r:
                best_r = gain / w
                best_e = (u, v)
        if best_e is None:
            break
        G.add_edge(best_e[0], best_e[1], km=float(D[best_e]))
        md, L, dm = peak_detour_matrix(G, n_peaks, D)
    return compact_graph(pts, G, n_peaks)


def add_detour_chords_and_prune(pts, G, n_peaks, D, detour_target):
    pts, G = planarize(pts, list(G.edges))
    md, L, dm = peak_detour_matrix(G, n_peaks, D)
    iu = np.triu_indices(n_peaks, 1)
    for _ in range(50):
        if md <= detour_target:
            break
        cur_det = dm / np.where(D > 0, D, 1.0)
        cands = []
        for i in range(n_peaks):
            for j in range(i + 1, n_peaks):
                if not G.has_edge(i, j) and cur_det[i, j] > 1.22:
                    cands.append(((cur_det[i, j] - 1.0) / (D[i, j] + 1.5), i, j))
        cands.sort(reverse=True)
        best_e = None
        best_r = 0.0
        for _, u, v in cands[:120]:
            w = float(D[u, v])
            du, dv = dm[u], dm[v]
            newd = np.minimum(du[:, None] + w + dv[None, :], dv[:, None] + w + du[None, :])
            gain = float((np.maximum(0.0, dm[iu] - newd[iu]) / D[iu]).mean())
            if gain / w > best_r:
                best_r = gain / w
                best_e = (u, v)
        if best_e is None:
            break
        pts, G = planarize(pts, list(G.edges) + [best_e])
        md, L, dm = peak_detour_matrix(G, n_peaks, D)

    for u, v in sorted(list(G.edges), key=lambda e: -G[e[0]][e[1]]["km"]):
        w = G[u][v]["km"]
        G.remove_edge(u, v)
        if not nx.is_connected(G) or peak_bridge_km(G, n_peaks) > 1e-6:
            G.add_edge(u, v, km=w)
            continue
        md2, L2, _ = peak_detour_matrix(G, n_peaks, D)
        if md2 > detour_target:
            G.add_edge(u, v, km=w)
        else:
            md, L = md2, L2

    pts, G = compact_graph(pts, G, n_peaks)
    pts, G = steiner_fermat_backbone(pts, G, n_peaks, D, detour_target, rounds=4)
    md, L, _ = peak_detour_matrix(G, n_peaks, D)
    return pts, G, L, md


def build_spanner_candidate(P, D, t, detour_target):
    n = len(P)
    edges = sorted((D[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for w, i, j in edges:
        if nx.has_path(G, i, j) and nx.shortest_path_length(G, i, j, weight="km") <= t * w:
            continue
        G.add_edge(i, j, km=float(w))
    pts = [P[i].copy() for i in range(n)]
    pts, G = augment_to_2ec_with_tjunctions(pts, G, n)
    return add_detour_chords_and_prune(pts, G, n, D, detour_target)


def build_milp_2ec_candidate(P, D, detour_target):
    n = len(P)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(edges)
    w = np.array([D[i, j] for i, j in edges], float)
    A = lil_matrix((n, m), dtype=float)
    for ei, (i, j) in enumerate(edges):
        A[i, ei] = 1.0
        A[j, ei] = 1.0
    extra = []
    G = None
    for _ in range(25):
        if extra:
            R = lil_matrix((len(extra), m), dtype=float)
            for ri, cs in enumerate(extra):
                for ci in cs:
                    R[ri, ci] = 1.0
            Ac = vstack([A, R]).tocsc()
        else:
            Ac = A.tocsc()
        lbc = np.r_[np.full(n, 2.0), np.full(len(extra), 2.0)]
        ubc = np.full(len(lbc), np.inf)
        res = milp(c=w, integrality=np.ones(m), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(Ac, lbc, ubc),
                   options={"time_limit": 5.0})
        if not res.success:
            return None
        sel = [edges[ei] for ei in range(m) if res.x[ei] > 0.5]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for u, v in sel:
            G.add_edge(u, v, km=float(D[u, v]))
        comps = list(nx.connected_components(G))
        if len(comps) > 1:
            for c in comps:
                cs = set(c)
                if len(cs) < n:
                    extra.append([ei for ei, (u, v) in enumerate(edges) if (u in cs) ^ (v in cs)])
        else:
            br = list(nx.bridges(G))
            if not br:
                break
            for bu, bv in br:
                H = G.copy()
                H.remove_edge(bu, bv)
                cs = nx.node_connected_component(H, bu)
                extra.append([ei for ei, (u, v) in enumerate(edges) if (u in cs) ^ (v in cs)])
    if G is None or not nx.is_connected(G) or list(nx.bridges(G)):
        return None
    pts = [P[i].copy() for i in range(n)]
    return add_detour_chords_and_prune(pts, G, n, D, detour_target)


def compute_exact_coverage(pts, edges, X, r=COVER_R):
    spts = []
    for u, v in edges:
        a, b = pts[u], pts[v]
        m = max(2, int(float(np.hypot(*(b - a))) / 0.05) + 1)
        spts.append(a + (b - a) * np.linspace(0, 1, m)[:, None])
    d = cKDTree(np.vstack(spts)).query(X[:, :2])[0]
    return d <= r


def bend_backbone_for_coverage(pts, G, n_peaks, X, D, detour_target):
    tot = float(X[:, 2].sum())
    pts = [p.copy() for p in pts]
    G = G.copy()
    covered = compute_exact_coverage(pts, list(G.edges), X, COVER_R)
    edges_init = sorted(list(G.edges), key=lambda e: -G[e[0]][e[1]]["km"])
    for u, v in edges_init:
        if not G.has_edge(u, v):
            continue
        w_old = G[u][v]["km"]
        if w_old < 2.2:
            continue
        a, b = pts[u], pts[v]
        ab = b - a
        perp = np.array([-ab[1], ab[0]]) / w_old
        mid = 0.5 * (a + b)
        unc = np.where(~covered)[0]
        if len(unc) == 0:
            break
        Xu = X[unc, :2]
        t_proj = ((Xu[:, 0] - a[0]) * ab[0] + (Xu[:, 1] - a[1]) * ab[1]) / (w_old * w_old)
        lat = (Xu[:, 0] - a[0]) * perp[0] + (Xu[:, 1] - a[1]) * perp[1]
        cand_mask = (t_proj > 0.12) & (t_proj < 0.88) & (np.abs(lat) > 0.65) & (np.abs(lat) < 2.8)
        if not cand_mask.any():
            continue
        cur_unc_idx = unc[cand_mask]
        X_loc = X[cur_unc_idx, :2]
        p_loc = X[cur_unc_idx, 2]
        best_opt = None
        best_ratio = 0.0
        for t_pos in (0.35, 0.5, 0.65):
            base = a + t_pos * ab
            for off in (-1.8, -1.2, -0.7, 0.7, 1.2, 1.8):
                mp = np.clip(base + off * perp, -CLIP_XY, CLIP_XY)
                d_add = float(np.hypot(*(mp - a)) + np.hypot(*(b - mp)) - w_old)
                if d_add < 0.05 or d_add > 1.4:
                    continue
                hit = (seg_dist_points(a, mp, X_loc) <= COVER_R) | (seg_dist_points(mp, b, X_loc) <= COVER_R)
                gain = float(p_loc[hit].sum())
                ratio = gain / d_add
                # Only bend if population gain per km is very high (beats spurs easily!)
                if ratio > best_ratio and gain / tot >= 0.0012:
                    best_ratio = ratio
                    best_opt = (mp, cur_unc_idx[hit])
        if best_opt is None:
            continue
        mp, hit_idx = best_opt
        nid = len(pts)
        G.remove_edge(u, v)
        G.add_node(nid)
        G.add_edge(u, nid, km=float(np.hypot(*(a - mp))))
        G.add_edge(nid, v, km=float(np.hypot(*(mp - b))))
        md2, _, _ = peak_detour_matrix(G, n_peaks, D)
        if md2 <= detour_target:
            pts.append(mp)
            covered[hit_idx] = True
        else:
            G.remove_edge(u, nid)
            G.remove_edge(nid, v)
            G.remove_node(nid)
            G.add_edge(u, v, km=w_old)
    return pts, G


def optimize_spur_tree(pts, G, n_peaks, base_nodes_count, X, target_cov):
    """Post-optimize coverage spurs: Fermat junctions + leaf tip shrinking + redundant leaf pruning."""
    pts = [p.copy() for p in pts]
    G = G.copy()
    tot = float(X[:, 2].sum())
    base_nodes = set(range(base_nodes_count))

    # Build quick coverage count map over edges
    def edge_key(u, v):
        return (u, v) if u < v else (v, u)

    def build_cov_map():
        eh = {}
        hc = np.zeros(len(X), dtype=np.int32)
        for u, v in G.edges:
            e = edge_key(u, v)
            h = np.where(seg_dist_points(pts[u], pts[v], X[:, :2]) <= SHRINK_R)[0]
            eh[e] = h
            hc[h] += 1
        return eh, hc

    # (a) Fermat Steiner junctions for sharp non-backbone leaf forks (leaves sharing same parent!)
    for u in list(G.nodes):
        leaves = [v for v in G.neighbors(u) if v not in base_nodes and G.degree(v) == 1]
        if len(leaves) < 2:
            continue
        used = set()
        pu = pts[u]
        for i in range(len(leaves)):
            v = leaves[i]
            if v in used:
                continue
            av = pts[v] - pu
            lv = float(np.hypot(*av))
            if lv < 0.35:
                continue
            best_w, best_save, best_sp = None, 0.08, None
            for j in range(i + 1, len(leaves)):
                w = leaves[j]
                if w in used:
                    continue
                aw = pts[w] - pu
                lw = float(np.hypot(*aw))
                if lw < 0.35:
                    continue
                if float(np.dot(av, aw) / (lv * lw)) < -0.1:
                    continue
                sp = fermat_point(pu, pts[v], pts[w])
                nlen = float(np.hypot(*(sp - pu)) + np.hypot(*(sp - pts[v])) + np.hypot(*(sp - pts[w])))
                save = (lv + lw) - nlen
                if save > best_save:
                    best_save = save
                    best_w = w
                    best_sp = sp
            if best_w is not None:
                # Verify coverage of cells hit by (u,v) and (u,w) isn't lost!
                old_h = np.where(
                    (seg_dist_points(pu, pts[v], X[:, :2]) <= SHRINK_R)
                    | (seg_dist_points(pu, pts[best_w], X[:, :2]) <= SHRINK_R)
                )[0]
                if len(old_h) > 0:
                    Xo = X[old_h, :2]
                    new_ok = (
                        (seg_dist_points(pu, best_sp, Xo) <= SHRINK_R)
                        | (seg_dist_points(best_sp, pts[v], Xo) <= SHRINK_R)
                        | (seg_dist_points(best_sp, pts[best_w], Xo) <= SHRINK_R)
                    ).all()
                else:
                    new_ok = True
                if new_ok:
                    nid = len(pts)
                    pts.append(best_sp)
                    G.remove_edge(u, v)
                    G.remove_edge(u, best_w)
                    G.add_node(nid)
                    G.add_edge(u, nid, km=float(np.hypot(*(pu - best_sp))))
                    G.add_edge(nid, v, km=float(np.hypot(*(best_sp - pts[v]))))
                    G.add_edge(nid, best_w, km=float(np.hypot(*(best_sp - pts[best_w]))))
                    used.add(v)
                    used.add(best_w)

    # (b) Binary-search shrink every non-backbone leaf tip back toward parent keeping unique cells covered
    edge_hits, hit_count = build_cov_map()
    for u in list(G.nodes):
        if u in base_nodes or u >= len(pts) or G.degree(u) != 1:
            continue
        v = next(iter(G.neighbors(u)))
        e = edge_key(u, v)
        h = edge_hits[e]
        uniq = h[hit_count[h] == 1]
        if len(uniq) == 0:
            # Drop completely redundant leaf!
            if float(X[hit_count > 0, 2].sum() / tot) >= target_cov:
                hit_count[h] -= 1
                G.remove_edge(u, v)
                G.remove_node(u)
                del edge_hits[e]
            continue
        a, b = pts[v], pts[u]
        Xu = X[uniq, :2]
        lo, hi = 0.0, 1.0
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            bm = a + mid * (b - a)
            if (seg_dist_points(a, bm, Xu) <= SHRINK_R).all():
                hi = mid
            else:
                lo = mid
        if hi < 0.99:
            new_b = a + hi * (b - a)
            new_len = float(np.hypot(*(new_b - a)))
            if new_len < 0.02:
                hit_count[h] -= 1
                G.remove_edge(u, v)
                G.remove_node(u)
                del edge_hits[e]
            else:
                pts[u] = new_b
                G[u][v]["km"] = new_len
                # Update edge hits cleanly
                hit_count[h] -= 1
                nh = np.where(seg_dist_points(a, new_b, X[:, :2]) <= SHRINK_R)[0]
                edge_hits[e] = nh
                hit_count[nh] += 1

    # (c) Prune lowest-value redundant leaves while staying strictly >= target_cov
    cur_cov = float(X[hit_count > 0, 2].sum() / tot)
    while cur_cov > target_cov:
        best = None
        for u in list(G.nodes):
            if u in base_nodes or G.degree(u) != 1:
                continue
            v = next(iter(G.neighbors(u)))
            e = edge_key(u, v)
            h = edge_hits[e]
            uniq = h[hit_count[h] == 1]
            upop = float(X[uniq, 2].sum() / tot)
            if cur_cov - upop >= target_cov:
                sc = upop / max(G[u][v]["km"], 1e-4)
                if best is None or sc < best[0]:
                    best = (sc, u, v, e, upop)
        if best is None:
            break
        _, u, v, e, upop = best
        hit_count[edge_hits[e]] -= 1
        G.remove_edge(u, v)
        G.remove_node(u)
        del edge_hits[e]
        cur_cov -= upop

    return compact_graph(pts, G, n_peaks)


def grow_spurs(pts, G, n_peaks, X, target_cov):
    pts = [p.copy() for p in pts]
    G = G.copy()
    base_nodes_count = len(pts)
    tot = float(X[:, 2].sum())
    s_xy = []
    for u, v in G.edges:
        a, b = pts[u], pts[v]
        m = max(2, int(float(np.hypot(*(b - a))) / 0.14) + 1)
        s_xy.append(a + (b - a) * np.linspace(0.0, 1.0, m)[:, None])
    s_xy = np.vstack(s_xy)

    d_cell, idx_cell = cKDTree(s_xy).query(X[:, :2])
    covered = d_cell <= COVER_R
    cur_cov = float(X[covered, 2].sum() / tot)
    if cur_cov >= target_cov:
        return pts, G

    gx, gy = np.meshgrid(np.arange(-29.75, 30.0, 0.45), np.arange(-29.75, 30.0, 0.45))
    Wg = np.c_[gx.ravel(), gy.ravel()]
    cell_tree = cKDTree(X[:, :2])
    Wg = Wg[cell_tree.query(Wg)[0] <= 0.96]
    w_nbrs = [np.array(nb, dtype=np.int32) for nb in cell_tree.query_ball_point(Wg, COVER_R)]
    rem_pop = np.where(covered, 0.0, X[:, 2])
    active_w = np.array([rem_pop[nb].sum() > 0 for nb in w_nbrs], bool)
    used_w = np.zeros(len(Wg), bool)

    d_w, idx_w = cKDTree(s_xy).query(Wg)

    # Track live edge list for fast snap_and_split via edge midpoint prefilter
    def snap_and_split(a_target):
        best_d = 1e18
        best_info = None
        for u, v in list(G.edges):
            proj, t, d = project_point_to_seg(a_target, pts[u], pts[v])
            if d < best_d:
                best_d = d
                best_info = (u, v, t, proj)
        u, v, t, proj = best_info
        if t <= 0.01 or float(np.hypot(*(proj - pts[u]))) < 0.04:
            return u, pts[u]
        if t >= 0.99 or float(np.hypot(*(proj - pts[v]))) < 0.04:
            return v, pts[v]
        nid = len(pts)
        pts.append(np.clip(proj, -CLIP_XY, CLIP_XY))
        G.remove_edge(u, v)
        G.add_node(nid)
        G.add_edge(u, nid, km=float(np.hypot(*(pts[u] - pts[nid]))))
        G.add_edge(nid, v, km=float(np.hypot(*(pts[nid] - pts[v]))))
        return nid, pts[nid]

    for _ in range(1800):
        if cur_cov >= target_cov:
            break
        unc = np.where(~covered)[0]
        if len(unc) == 0:
            break
        aw_idx = np.where(active_w & (~used_w) & (d_w > 0.06))[0]
        cands = []
        if len(aw_idx) > 0:
            gains = np.array([rem_pop[w_nbrs[i]].sum() for i in aw_idx])
            nz = gains > 0
            active_w[aw_idx[~nz]] = False
            aw_idx = aw_idx[nz]
            gains = gains[nz]
            if len(aw_idx) > 0:
                sc = gains / np.maximum(0.14, d_w[aw_idx])
                k = min(20, len(sc))
                top_local = np.argpartition(-sc, k - 1)[:k]
                for tl in top_local:
                    wi = int(aw_idx[tl])
                    cands.append((s_xy[idx_w[wi]], Wg[wi], wi))
        du = d_cell[unc]
        pu = X[unc, 2]
        sc_u = pu / np.maximum(0.16, du - 0.92)
        ku = min(14, len(sc_u))
        top_u = np.argpartition(-sc_u, ku - 1)[:ku]
        for tl in top_u:
            ui = int(unc[tl])
            a = s_xy[idx_cell[ui]]
            vec = X[ui, :2] - a
            dab = float(np.hypot(vec[0], vec[1]))
            if dab <= COVER_R:
                continue
            b = np.clip(a + vec * ((dab - 0.94) / dab), -CLIP_XY, CLIP_XY)
            cands.append((a, b, -1))

        X_unc = X[unc, :2]
        p_unc = X[unc, 2]
        best_r = -1.0
        best_choice = None
        for a, b, wi in cands:
            dab = float(np.hypot(*(b - a)))
            if dab < 0.03:
                if wi >= 0:
                    used_w[wi] = True
                continue
            hmask = seg_dist_points(a, b, X_unc) <= COVER_R
            g = float(p_unc[hmask].sum())
            if g <= 0:
                continue
            hit_pts = X_unc[hmask]
            vec = b - a
            lo, hi = 0.0, 1.0
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                if (seg_dist_points(a, a + mid * vec, hit_pts) <= COVER_R).all():
                    hi = mid
                else:
                    lo = mid
            b_shr = a + hi * vec
            add_len = max(0.03, float(np.hypot(*(b_shr - a))))
            r = g / add_len
            if r > best_r:
                best_r = r
                best_choice = (a, b_shr, wi, unc[hmask])
        if best_choice is None:
            break
        a, b_shr, wi, hit_idx = best_choice
        if wi >= 0:
            used_w[wi] = True
        anchor_id, anchor_pt = snap_and_split(a)
        tip_id = len(pts)
        pts.append(np.clip(b_shr, -CLIP_XY, CLIP_XY))
        G.add_node(tip_id)
        actual_len = float(np.hypot(*(pts[tip_id] - anchor_pt)))
        if actual_len > 1e-6:
            G.add_edge(anchor_id, tip_id, km=actual_len)
        covered[hit_idx] = True
        rem_pop[hit_idx] = 0.0
        cur_cov = float(X[covered, 2].sum() / tot)
        m = max(2, int(actual_len / 0.14) + 1)
        newp = anchor_pt + (pts[tip_id] - anchor_pt) * np.linspace(0.0, 1.0, m)[:, None]
        off = len(s_xy)
        s_xy = np.vstack([s_xy, newp])
        nt = cKDTree(newp)
        if len(aw_idx) > 0:
            nd_w, ni_w = nt.query(Wg[aw_idx])
            imp = nd_w < d_w[aw_idx]
            d_w[aw_idx[imp]] = nd_w[imp]
            idx_w[aw_idx[imp]] = off + ni_w[imp]
        u2 = np.where(~covered)[0]
        if len(u2) > 0:
            nd_u, ni_u = nt.query(X[u2, :2])
            imp = nd_u < d_cell[u2]
            d_cell[u2[imp]] = nd_u[imp]
            idx_cell[u2[imp]] = off + ni_u[imp]

    return optimize_spur_tree(pts, G, n_peaks, base_nodes_count, X, target_cov)


def core_nodes_mask(G, n_peaks):
    H = G.copy()
    q = [u for u in H if u >= n_peaks and H.degree(u) <= 1]
    while q:
        u = q.pop()
        if u not in H or u < n_peaks or H.degree(u) > 1:
            continue
        nbs = list(H.neighbors(u))
        H.remove_node(u)
        for v in nbs:
            if v >= n_peaks and H.degree(v) <= 1:
                q.append(v)
    return set(H.nodes)


def soap_film_contract(pts, G, n_peaks, X, D, detour_limit=DETOUR_TARGET):
    """Pull non-peak vertices toward neighbor Weiszfeld median keeping covered cells within SHRINK_R."""
    pts = [p.copy() for p in pts]
    G = G.copy()
    core = core_nodes_mask(G, n_peaks)
    Xxy = X[:, :2]
    xx, xy = X[:, 0], X[:, 1]

    def ek(u, v):
        return (u, v) if u < v else (v, u)

    def eh_of(u, v):
        a, b = pts[u], pts[v]
        mx0, mx1 = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        my0, my1 = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        idx = np.where((xx >= mx0 - 1.0) & (xx <= mx1 + 1.0) & (xy >= my0 - 1.0) & (xy <= my1 + 1.0))[0]
        if len(idx) == 0:
            return idx
        return idx[seg_dist_points(a, b, Xxy[idx]) <= SHRINK_R]

    eh = {}
    hc = np.zeros(len(X), dtype=np.int32)
    for u, v in G.edges:
        h = eh_of(u, v)
        eh[ek(u, v)] = h
        hc[h] += 1

    for _ in range(3):
        moved = 0
        for u in list(G.nodes):
            if u < n_peaks or G.degree(u) == 0:
                continue
            nbs = list(G.neighbors(u))
            if len(nbs) == 1:
                tgt = pts[nbs[0]]
            else:
                num = np.zeros(2)
                den = 0.0
                for v in nbs:
                    d = max(float(np.hypot(*(pts[v] - pts[u]))), 1e-4)
                    num += pts[v] / d
                    den += 1.0 / d
                tgt = num / den
            if float(np.hypot(*(tgt - pts[u]))) < 0.025:
                continue
            inc = [ek(u, v) for v in nbs]
            old_h = np.unique(np.concatenate([eh[e] for e in inc])) if inc else np.array([], dtype=np.int32)
            for e in inc:
                hc[eh[e]] -= 1
            uniq = old_h[hc[old_h] == 0]
            Xu = Xxy[uniq] if len(uniq) > 0 else None
            old_p = pts[u].copy()
            old_len = sum(float(np.hypot(*(old_p - pts[v]))) for v in nbs)

            def valid(alpha):
                np_ = old_p + alpha * (tgt - old_p)
                if sum(float(np.hypot(*(np_ - pts[v]))) for v in nbs) >= old_len - 1e-4:
                    return False
                if Xu is not None and len(Xu) > 0:
                    ok = np.zeros(len(Xu), dtype=bool)
                    for v in nbs:
                        ok |= seg_dist_points(np_, pts[v], Xu) <= SHRINK_R
                    if not ok.all():
                        return False
                return True

            best_a = 0.0
            if valid(1.0):
                best_a = 1.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    if valid(mid):
                        best_a = mid
                        lo = mid
                    else:
                        hi = mid
            if best_a > 0.05:
                pts[u] = np.clip(old_p + best_a * (tgt - old_p), -CLIP_XY, CLIP_XY)
                for v in nbs:
                    G[u][v]["km"] = float(np.hypot(*(pts[u] - pts[v])))
                ok_det = True
                if u in core:
                    md, _, _ = peak_detour_matrix(G, n_peaks, D)
                    ok_det = md <= detour_limit
                if ok_det:
                    moved += 1
                    for e in inc:
                        nh = eh_of(e[0], e[1])
                        eh[e] = nh
                        hc[nh] += 1
                    continue
                pts[u] = old_p
                for v in nbs:
                    G[u][v]["km"] = float(np.hypot(*(pts[u] - pts[v])))
            for e in inc:
                hc[eh[e]] += 1
        if moved == 0:
            break
    return compact_graph(pts, G, n_peaks)


def solve_city(city, detour_target=DETOUR_TARGET, target_cov=TARGET_COV):
    P = np.array(city["peaks"], float)
    X = np.array(city["people"], float)
    n = len(P)
    D = cdist(P, P)
    np.fill_diagonal(D, 1.0)

    candidates = []
    mc = build_milp_2ec_candidate(P, D, detour_target)
    if mc is not None:
        candidates.append(("milp-2ec", *mc))
    for t in (2.2, 2.6):
        cand = build_spanner_candidate(P, D, t, detour_target)
        candidates.append((f"spanner-{t}", *cand))

    valid = [c for c in candidates if c[4] <= detour_target + 0.01 and peak_bridge_km(c[2], n) <= 1e-6]
    if not valid:
        valid = candidates
    _, pts, G, _, _ = min(valid, key=lambda c: c[3])

    pts, G = bend_backbone_for_coverage(pts, G, n, X, D, detour_target)
    pts, G = grow_spurs(pts, G, n, X, target_cov)
    pts, G = soap_film_contract(pts, G, n, X, D, detour_limit=detour_target)

    nodes = [[round(float(np.clip(pts[i][0], -CLIP_XY, CLIP_XY)), 4),
              round(float(np.clip(pts[i][1], -CLIP_XY, CLIP_XY)), 4)] for i in range(len(pts))]
    for i in range(n):
        nodes[i] = [float(P[i, 0]), float(P[i, 1])]
    links = [[int(u), int(v)] for u, v in G.edges if u != v]
    return {"nodes": nodes, "links": links, "peaks": list(range(n))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    out = solve_city(city)
    json.dump(out, open(sys.argv[2], "w"))
