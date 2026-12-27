# MIT License
# Copyright (c) 2026 Slime Mould Railway Optimizer Contributors
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

"""Deterministic geometric railway network optimizer (`entry.py`).

Usage:
    python entry.py city.json network.json

Algorithm overview:
1. Blind Urban-Scaling Target Estimation:
   Estimates out-of-sample-safe `people_near` and `mean_detour` targets purely
   from the city's 1-km local density viability distribution, greedy 1-km disk
   capacity curve, marginal coverage-efficiency elbow, and metropolitan scale.
2. Multi-Topology 2-Edge-Connected Planar Spanner Tournament (Stage A):
   Evaluates four complementary 2-edge-connected spanner families over all peaks:
   - Whitney Multi-Gate Orbital-Core Ear Spanners (an inner orbital ring + cross
     core with multi-gate Clarke-Wright suburban ears avoiding duplicate inner spokes),
   - Euclidean & Population-weighted TSP cycles,
   - Clarke-Wright radial flower spanners, and
   - Live-planarized Althofer greedy t-spanners.
   Each candidate is augmented with hybrid crossing diameter chords and pinch-neck
   T-stitches. Placing all peaks inside one 2-edge-connected core guarantees
   `cut_off_share` is identically 0.0000 for every subset of counted peaks.
3. Repulsive Corridor Routing & Multi-Hop Suburban Metro Spurs (Stage B):
   Routes backbone links through uncovered high-density pockets via layered
   Viterbi dynamic programming, then grows 1-, 2-, and 3-segment ridge-following
   Steiner metro branches (plus existing branch-tip extensions) stopping ~0.9 km
   short of pocket boundaries to exploit the 1-km semicircle end-cap.
4. Ear Swaps, Fermat 120-deg Relaxation, Bend Straightening & Tip Retraction (Stage C):
   Replaces long rural loop arcs via nearby coverage branches, prunes redundant
   links, relaxes T-junctions toward 120-degree Steiner Y-junctions, straightens
   superseded degree-2 bends, and retracts every leaf tip to minimum valid length.
"""

import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as cs_dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

BOX_HALF = 30.0


def estimate_targets(people, peaks):
    """Derive out-of-sample-safe coverage & detour targets purely from (people, peaks)."""
    X = np.asarray(people, dtype=np.float64)
    pops = X[:, 2]
    tot_pop = float(pops.sum())
    if tot_pop <= 0.0 or len(X) == 0:
        return 0.75, 1.30, 250.0
    pop_m = tot_pop / 1e6

    tree = cKDTree(X[:, :2])
    nb1 = tree.query_ball_point(X[:, :2], 1.0)
    disk1_pop = np.array([pops[idx].sum() for idx in nb1], dtype=np.float64)
    disk1_dens = disk1_pop / math.pi

    # 1. Urban rail density-viability envelope
    s1500 = float(pops[disk1_dens >= 1500.0].sum() / tot_pop)
    s2000 = float(pops[disk1_dens >= 2000.0].sum() / tot_pop)
    demand_env = 0.35 * s1500 + 0.65 * s2000 + 0.012

    # 2. Spatial track-capacity & marginal disk elbow curve
    rows_i, cols_j = [], []
    for i, nb in enumerate(nb1):
        rows_i.extend([i] * len(nb))
        cols_j.extend(nb)
    a_mat = csr_matrix((np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_j)), shape=(len(X), len(X)))

    n_cap = int(round(218.0 + 80.0 * math.log(max(1.0, pop_m / 2.5))))
    rem = pops.copy()
    cum_share = 0.0
    cap_env = 0.855
    marg_env = 0.855
    marg_share_at_target = 0.0012

    max_disks = max(n_cap + 5, 440)
    for b in range(1, max_disks + 1):
        gains = a_mat @ rem
        best = int(np.argmax(gains))
        g = float(gains[best])
        if g <= 0.0:
            cap_env = min(cap_env, cum_share)
            marg_env = min(marg_env, cum_share)
            break
        rem[nb1[best]] = 0.0
        g_share = g / tot_pop
        cum_share += g_share
        if b == n_cap:
            cap_env = cum_share
            marg_share_at_target = max(0.0005, g_share)
        if b >= 155 and marg_env >= 0.855 and g_share < 0.00108 and g < 8500.0:
            marg_env = cum_share

    raw_target = min(demand_env, cap_env, marg_env)
    low_clamp = min(0.57, max(0.42, cap_env))
    target_pn = float(np.clip(raw_target, low_clamp, 0.850))

    # Population-scaled safe detour ceiling: tighter for megacities (~1.29), relaxed for smaller radial cities (~1.34)
    target_det = float(np.clip(1.342 - 0.024 * math.log(max(1.0, pop_m / 2.5)), 1.290, 1.342))
    km_per_unit_pn = float(np.clip(1.55 / max(0.0006, marg_share_at_target), 120.0, 500.0))
    return target_pn, target_det, km_per_unit_pn


def planarize_graph(coords, edges, n_protected=0, tol=1e-4):
    """Split intersecting segments at exact 2D crossings while preserving indices 0..len(coords)-1."""
    pts = [tuple(map(float, p)) for p in coords]
    n_orig = len(pts)
    n_prot = max(n_protected, n_orig)

    def find_or_add_pt(x, y):
        x = float(np.clip(x, -BOX_HALF, BOX_HALF))
        y = float(np.clip(y, -BOX_HALF, BOX_HALF))
        for idx, (px, py) in enumerate(pts):
            thresh = 1e-4 if idx < n_prot else 0.015
            if math.hypot(px - x, py - y) <= thresh:
                return idx
        pts.append((x, y))
        return len(pts) - 1

    segs, seen_s = [], set()
    for u, v in edges:
        iu, iv = int(u), int(v)
        if iu != iv:
            key = (min(iu, iv), max(iu, iv))
            if key not in seen_s:
                seen_s.add(key)
                segs.append(key)

    splits = {i: [(0.0, segs[i][0]), (1.0, segs[i][1])] for i in range(len(segs))}
    for i in range(len(segs)):
        u1, v1 = segs[i]
        x1, y1 = pts[u1]
        x2, y2 = pts[v1]
        dx1, dy1 = x2 - x1, y2 - y1
        for j in range(i + 1, len(segs)):
            u2, v2 = segs[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            x3, y3 = pts[u2]
            x4, y4 = pts[v2]
            dx2, dy2 = x4 - x3, y4 - y3
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) < 1e-9:
                continue
            t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
            u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
            if tol < t < 1.0 - tol and tol < u < 1.0 - tol:
                w = find_or_add_pt(x1 + t * dx1, y1 + t * dy1)
                splits[i].append((t, w))
                splits[j].append((u, w))

    G = nx.Graph()
    for idx, p in enumerate(pts):
        G.add_node(idx, xy=p)
    for i in range(len(segs)):
        chain = sorted(splits[i], key=lambda item: item[0])
        for (_, a), (_, b) in zip(chain, chain[1:]):
            if a != b:
                G.add_edge(a, b, km=math.dist(pts[a], pts[b]))
    return pts, G


def sample_edges_points(pts, edges, step=0.05):
    """Exact 0.05-km linear interpolation along segments matching check.py."""
    if not edges:
        return np.zeros((1, 2), dtype=np.float64)
    arr = []
    for u, v in edges:
        p = pts[u]
        q = pts[v]
        dx, dy = q[0] - p[0], q[1] - p[1]
        d = math.hypot(dx, dy)
        m = max(2, int(d / step) + 1)
        t = np.linspace(0.0, 1.0, m)
        arr.append(np.column_stack([p[0] + dx * t, p[1] + dy * t]))
    return np.vstack(arr)


def fast_peak_distances(G, k, max_node_idx=None):
    """C-accelerated multi-source Dijkstra from peaks 0..k-1 via scipy.sparse.csgraph."""
    if max_node_idx is None:
        max_node_idx = max(G.nodes()) + 1 if G.number_of_nodes() > 0 else k
    n = max(k, max_node_idx)
    edges = list(G.edges(data="km"))
    if not edges:
        return np.full((k, n), np.inf)
    us = np.fromiter((e[0] for e in edges), dtype=np.int32, count=len(edges))
    vs = np.fromiter((e[1] for e in edges), dtype=np.int32, count=len(edges))
    ws = np.fromiter((e[2] for e in edges), dtype=np.float64, count=len(edges))
    mat = csr_matrix((ws, (us, vs)), shape=(n, n))
    return cs_dijkstra(mat, directed=False, indices=np.arange(k))


def check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub):
    """Verify all k peaks sit in one 2-edge-connected component (cut_off == 0) and meet detour bounds."""
    if k <= 1:
        return True, 1.0, 1.0
    if G.number_of_nodes() < k or 0 not in G:
        return False, 999.0, 999.0

    max_n = max(G.nodes()) + 1
    pk_to_all = fast_peak_distances(G, k, max_n)
    dist_mat = pk_to_all[:, :k]
    if not np.all(np.isfinite(dist_mat[0])):
        return False, 999.0, 999.0

    iu, ju = np.triu_indices(k, 1)
    denom = np.maximum(1e-6, D_peaks[iu, ju])
    pdet = np.ones((k, k), dtype=np.float64)
    pdet[iu, ju] = pdet[ju, iu] = dist_mat[iu, ju] / denom
    d_all = float(pdet[iu, ju].mean())
    if d_all > max_all:
        return False, d_all, 999.0

    ms = min(k, 28)
    if ms >= 2:
        ius, jus = np.triu_indices(ms, 1)
        c_idx = radii_order[:ms]
        d_top = float(pdet[:ms, :ms][ius, jus].mean())
        d_cen = float(pdet[np.ix_(c_idx, c_idx)][ius, jus].mean())
        ms20 = min(k, 20)
        iu20, ju20 = np.triu_indices(ms20, 1)
        c20 = radii_order[:ms20]
        d_cen20 = float(pdet[np.ix_(c20, c20)][iu20, ju20].mean()) if ms20 >= 2 else d_cen
        d_sub = max(d_top, d_cen, d_cen20)
    else:
        d_sub = d_all
    if d_sub > max_sub:
        return False, d_all, d_sub

    comp0_nodes = np.where(np.isfinite(pk_to_all[0]))[0].tolist()
    G_sub = G.subgraph(comp0_nodes).copy()
    G_sub.remove_edges_from(nx.bridges(G_sub))
    c0 = nx.node_connected_component(G_sub, 0)
    if not all(p in c0 for p in range(k)):
        return False, d_all, d_sub

    return True, d_all, d_sub


def clean_and_contract_graph(pts, G, k, contract_collinear=True):
    """Keep peak-0 connected component, optionally contract collinear degree-2 non-peak vertices, reindex 0..k-1."""
    comp0 = nx.node_connected_component(G, 0)
    G2 = G.subgraph(comp0).copy()
    if contract_collinear:
        changed = True
        while changed:
            changed = False
            for u in sorted(list(G2.nodes())):
                if u >= k and u in G2 and G2.degree(u) == 2:
                    a, b = list(G2.neighbors(u))
                    pa, pu, pb = pts[a], pts[u], pts[b]
                    d_direct = math.dist(pa, pb)
                    d_via = math.dist(pa, pu) + math.dist(pu, pb)
                    if d_via - d_direct <= 0.005 and not G2.has_edge(a, b):
                        G2.remove_node(u)
                        G2.add_edge(a, b, km=d_direct)
                        changed = True
    old_nodes = list(range(k)) + [u for u in sorted(G2.nodes()) if u >= k]
    remap = {old: new for new, old in enumerate(old_nodes)}
    new_pts = [pts[old] for old in old_nodes]
    G_out = nx.Graph()
    for idx, p in enumerate(new_pts):
        G_out.add_node(idx, xy=p)
    for u, v in sorted(G2.edges()):
        nu, nv = remap[u], remap[v]
        G_out.add_edge(nu, nv, km=math.dist(new_pts[nu], new_pts[nv]))
    return new_pts, G_out


def solve_pop_aware_tsp(peaks, people, pop_weight=0.0):
    """Deterministic multi-start 2-opt TSP over peaks with optional population-corridor discount."""
    k = len(peaks)
    if k <= 3:
        return list(range(k))
    D = cdist(peaks, peaks)
    C = D.copy()
    if pop_weight > 0.0 and len(people) > 0:
        X = people[:, :2]
        pops = people[:, 2]
        tot_pop = max(1.0, float(pops.sum()))
        cell_tree = cKDTree(X)
        for i in range(k):
            for j in range(i + 1, k):
                if D[i, j] <= 20.0:
                    m = max(2, int(D[i, j] / 0.30) + 1)
                    spts = peaks[i] + (peaks[j] - peaks[i]) * np.linspace(0.0, 1.0, m)[:, None]
                    cset = set()
                    for nb in cell_tree.query_ball_point(spts, 1.0):
                        cset.update(nb)
                    psh = float(pops[list(cset)].sum() / tot_pop) if cset else 0.0
                    C[i, j] = C[j, i] = D[i, j] * (1.0 - min(pop_weight, 3.0 * psh))

    best_tour, best_cost = None, 1e18
    for s in range(k):
        unvis = set(range(k))
        unvis.remove(s)
        tour, cur = [s], s
        while unvis:
            nxt = min(unvis, key=lambda j: (round(float(C[cur, j]), 8), j))
            unvis.remove(nxt)
            tour.append(nxt)
            cur = nxt
        for _ in range(150):
            improved = False
            for i in range(k - 1):
                a, b = tour[i], tour[i + 1]
                cab = C[a, b]
                for j in range(i + 2, k - (1 if i == 0 else 0)):
                    c, d = tour[j], tour[(j + 1) % k]
                    if C[a, c] + C[b, d] + 1e-9 < cab + C[c, d]:
                        tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                        cab = C[tour[i], tour[i + 1]]
                        improved = True
            if not improved:
                break
        tc = sum(C[tour[i], tour[(i + 1) % k]] for i in range(k))
        if tc < best_cost - 1e-9:
            best_cost = tc
            best_tour = tour
    return best_tour


def seed_orbital_ear_spanner(peaks, people, core_frac=0.38, max_ear_size=9, alpha=1.08):
    """Whitney Multi-Gate Orbital-Core Ear Decomposition:
    Builds a compact 2-EC ring+cross core over the inner `core_frac` peaks, then attaches
    Clarke-Wright outer ears sequentially onto the nearest gates of the growing 2-EC core."""
    k = len(peaks)
    if k <= 5:
        tour = solve_pop_aware_tsp(peaks, people, 0.0)
        return planarize_graph(peaks, [(tour[i], tour[(i + 1) % k]) for i in range(k)], n_protected=k)

    D = cdist(peaks, peaks)
    cx, cy = float(peaks[:, 0].mean()), float(peaks[:, 1].mean())
    radii = np.hypot(peaks[:, 0] - cx, peaks[:, 1] - cy)
    n_core = max(4, min(k - 2, int(round(core_frac * k))))
    core_idx = sorted(np.argsort(radii, kind="stable")[:n_core].tolist())
    core_set = set(core_idx)
    outer_idx = [i for i in range(k) if i not in core_set]

    core_peaks = peaks[core_idx]
    core_tour = solve_pop_aware_tsp(core_peaks, people, pop_weight=0.10)
    edges = [(core_idx[core_tour[i]], core_idx[core_tour[(i + 1) % n_core]]) for i in range(n_core)]

    angles = np.arctan2(core_peaks[:, 1] - core_peaks[:, 1].mean(), core_peaks[:, 0] - core_peaks[:, 0].mean())
    c_rad = np.hypot(core_peaks[:, 0] - core_peaks[:, 0].mean(), core_peaks[:, 1] - core_peaks[:, 1].mean())
    for target_ang in (0.0, 0.5 * math.pi):
        s1 = max(range(n_core), key=lambda idx: c_rad[idx] * math.cos(angles[idx] - target_ang))
        s2 = max(range(n_core), key=lambda idx: c_rad[idx] * math.cos(angles[idx] - (target_ang + math.pi)))
        if s1 != s2:
            edges.append((core_idx[s1], core_idx[s2]))

    gate_d = {i: float(min(D[i, g] for g in core_idx)) for i in outer_idx}
    routes = [[i] for i in outer_idx]
    savings = []
    for ia in range(len(outer_idx)):
        i = outer_idx[ia]
        for ib in range(ia + 1, len(outer_idx)):
            j = outer_idx[ib]
            s = gate_d[i] + gate_d[j] - alpha * float(D[i, j])
            savings.append((round(s, 8), -i, -j, i, j))
    savings.sort(reverse=True)

    for s, _, _, i, j in savings:
        if s <= 0.0:
            break
        ri = rj = None
        for r_idx, r in enumerate(routes):
            if r[0] == i or r[-1] == i:
                ri = r_idx
            if r[0] == j or r[-1] == j:
                rj = r_idx
        if ri is None or rj is None or ri == rj:
            continue
        if len(routes[ri]) + len(routes[rj]) > max_ear_size:
            continue
        A, B = routes[ri], routes[rj]
        if A[-1] != i:
            A = list(reversed(A))
        if B[0] != j:
            B = list(reversed(B))
        for r_idx in sorted((ri, rj), reverse=True):
            routes.pop(r_idx)
        routes.append(A + B)

    routes.sort(key=lambda r: (round(min(gate_d[u] for u in r), 8), r[0]))
    in_2ec = set(core_idx)

    for r in routes:
        avail = sorted(in_2ec)
        if len(r) == 1:
            u = r[0]
            g1 = min(avail, key=lambda g: (round(float(D[u, g]), 8), g))
            g2 = min((g for g in avail if g != g1), key=lambda g: (round(float(D[u, g]), 8), g))
            edges.extend([(g1, u), (u, g2)])
            in_2ec.add(u)
        else:
            g1 = min(avail, key=lambda g: (round(float(D[r[0], g]), 8), g))
            g2 = min(avail, key=lambda g: (round(float(D[r[-1], g]), 8), g))
            path = [g1] + list(r) + [g2]
            m_p = len(path)
            for _ in range(40):
                imp = False
                for a in range(m_p - 2):
                    u, v = path[a], path[a + 1]
                    for b in range(a + 2, m_p - 1):
                        w, z = path[b], path[b + 1]
                        if D[u, w] + D[v, z] + 1e-9 < D[u, v] + D[w, z]:
                            path[a + 1 : b + 1] = reversed(path[a + 1 : b + 1])
                            u, v = path[a], path[a + 1]
                            imp = True
                ng1 = min(avail, key=lambda g: (round(float(D[path[1], g]), 8), g))
                ng2 = min(avail, key=lambda g: (round(float(D[path[-2], g]), 8), g))
                if ng1 != path[0] or ng2 != path[-1]:
                    path[0], path[-1] = ng1, ng2
                    imp = True
                if not imp:
                    break
            for a, b in zip(path, path[1:]):
                edges.append((a, b))
            in_2ec.update(r)

    return planarize_graph(peaks, edges, n_protected=k)


def seed_clarke_wright_flower(peaks, hub_idx, max_petal_size=16, alpha=1.12):
    """Build a single-hub multi-petal 2-EC flower graph via Clarke-Wright savings + 2-opt."""
    k = len(peaks)
    if k <= 3:
        return planarize_graph(peaks, [(i, (i + 1) % k) for i in range(k)], n_protected=k)
    D = cdist(peaks, peaks)
    routes = [[i] for i in range(k) if i != hub_idx]
    savings = []
    for i in range(k):
        if i == hub_idx:
            continue
        for j in range(i + 1, k):
            if j == hub_idx:
                continue
            s = D[i, hub_idx] + D[hub_idx, j] - alpha * D[i, j]
            savings.append((round(float(s), 8), -i, -j, i, j))
    savings.sort(reverse=True)

    for s, _, _, i, j in savings:
        if s <= 0.0:
            break
        ri = rj = None
        for idx, r in enumerate(routes):
            if r[0] == i or r[-1] == i:
                ri = idx
            if r[0] == j or r[-1] == j:
                rj = idx
        if ri is None or rj is None or ri == rj:
            continue
        if len(routes[ri]) + len(routes[rj]) > max_petal_size:
            continue
        A, B = routes[ri], routes[rj]
        if A[-1] != i:
            A = list(reversed(A))
        if B[0] != j:
            B = list(reversed(B))
        for idx in sorted((ri, rj), reverse=True):
            routes.pop(idx)
        routes.append(A + B)

    edges, singletons = [], []
    for r in routes:
        if len(r) == 1:
            singletons.append(r[0])
            continue
        cyc = [hub_idx] + r
        m = len(cyc)
        for _ in range(50):
            imp = False
            for a in range(m - 1):
                u, v = cyc[a], cyc[a + 1]
                for b in range(a + 2, m - (1 if a == 0 else 0)):
                    w, z = cyc[b], cyc[(b + 1) % m]
                    if D[u, w] + D[v, z] + 1e-9 < D[u, v] + D[w, z]:
                        cyc[a + 1 : b + 1] = reversed(cyc[a + 1 : b + 1])
                        u, v = cyc[a], cyc[a + 1]
                        imp = True
            if not imp:
                break
        for idx in range(m):
            edges.append((cyc[idx], cyc[(idx + 1) % m]))

    for u in singletons:
        edges.append((hub_idx, u))
        others = [v for v in range(k) if v != u and v != hub_idx]
        if others:
            v_near = min(others, key=lambda v: (D[u, v], v))
            edges.append((u, v_near))
    return planarize_graph(peaks, edges, n_protected=k)


def seed_live_planar_spanner(peaks, people, t_factor=2.40):
    """Build live-planarized Althofer greedy t-spanner and close remaining leaf bridges into 2-EC."""
    k = len(peaks)
    D_peaks = cdist(peaks, peaks)
    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cell_tree = cKDTree(X)

    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(D_peaks[i, j])
            if d <= 18.0:
                m = max(2, int(d / 0.35) + 1)
                spts = peaks[i] + (peaks[j] - peaks[i]) * np.linspace(0.0, 1.0, m)[:, None]
                cset = set()
                for nb in cell_tree.query_ball_point(spts, 1.0):
                    cset.update(nb)
                psh = float(pops[list(cset)].sum() / tot_pop) if cset else 0.0
                eff = d * (1.0 - min(0.14, 2.8 * psh))
            else:
                eff = d
            pairs.append((round(eff, 8), d, i, j))
    pairs.sort()

    pts = [tuple(map(float, p)) for p in peaks]
    G = nx.Graph()
    for i in range(k):
        G.add_node(i, xy=pts[i])

    for _, d, u, v in pairs:
        if nx.has_path(G, u, v):
            if nx.shortest_path_length(G, u, v, weight="km") <= t_factor * d:
                continue
        pts, G = planarize_graph(pts, list(G.edges()) + [(u, v)], n_protected=k)

    for _ in range(k + 12):
        H = G.copy()
        bridges = list(nx.bridges(H))
        H.remove_edges_from(bridges)
        comp = {u: cid for cid, c in enumerate(nx.connected_components(H)) for u in sorted(c)}
        if len({comp[p] for p in range(k)}) <= 1:
            break
        BT = nx.Graph()
        for cid in set(comp.values()):
            BT.add_node(cid)
        for a, b in bridges:
            BT.add_edge(comp[a], comp[b], km=G[a][b]["km"])
        bt_paths = dict(nx.all_pairs_shortest_path(BT))
        held = {cid: 0 for cid in BT.nodes()}
        for p in range(k):
            held[comp[p]] += 1
        root = comp[0]
        par = {ch: pa for pa, ch in nx.dfs_edges(BT, root)}
        below, active_b = {}, set()
        for uc in nx.dfs_postorder_nodes(BT, root):
            below[uc] = below.get(uc, 0) + held[uc]
            if uc in par:
                below[par[uc]] = below.get(par[uc], 0) + below[uc]
                if 0 < below[uc] < k:
                    active_b.add((min(uc, par[uc]), max(uc, par[uc])))
        if not active_b:
            break
        n_nodes = len(pts)
        dmat = cdist(np.array(pts, float), np.array(pts, float))
        best_sc, best_e = 1e18, None
        for u in range(n_nodes):
            cu = comp[u]
            for v in range(u + 1, n_nodes):
                cv = comp[v]
                if cu == cv or G.has_edge(u, v):
                    continue
                pth = bt_paths[cu][cv]
                cov = sum(1 for x, y in zip(pth, pth[1:]) if (min(x, y), max(x, y)) in active_b)
                if cov > 0:
                    sc = float(dmat[u, v]) / (cov ** 0.70)
                    if sc < best_sc - 1e-9:
                        best_sc = sc
                        best_e = (u, v)
        if best_e is None:
            break
        pts, G = planarize_graph(pts, list(G.edges()) + [best_e], n_protected=k)
    return pts, G


def project_pt_seg(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return x1, y1, 0.0, math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    qx, qy = x1 + t * dx, y1 + t * dy
    return qx, qy, t, math.hypot(px - qx, py - qy)


def polish_2ec_backbone(peaks, people, pts, G, max_all, max_sub):
    """Hybrid chord augmentation (peak-to-peak crossing diameters + perpendicular pinch-neck T-stitches),
    followed by pop-aware pruning, ear-swap local search, and Weiszfeld junction relaxation."""
    k = len(peaks)
    if k <= 2:
        return pts, G
    D_peaks = cdist(peaks, peaks)
    radii_order = np.argsort(np.hypot(peaks[:, 0], peaks[:, 1]), kind="stable")
    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cell_tree = cKDTree(X)

    for _ in range(18):
        ok, d_all, d_sub = check_2ec_and_detours(G, k, D_peaks, radii_order, 99.0, 99.0)
        if ok and d_all <= max_all and d_sub <= max_sub:
            break

        max_n = max(G.nodes()) + 1
        pk_to_all = fast_peak_distances(G, k, max_n)
        pk_dist = pk_to_all[:, :k]

        cand_long, cand_short = [], []
        for u in range(k):
            for v in range(u + 1, k):
                if G.has_edge(u, v):
                    continue
                ed = max(1e-6, float(D_peaks[u, v]))
                gd = float(pk_dist[u, v])
                if gd <= 1.24 * ed:
                    continue
                cand_long.append((round((gd - ed) / (ed ** 0.35), 8), -u, -v, ("pp", u, v, ed)))
                cand_short.append((round((gd / ed - 1.0) / (ed ** 0.55), 8), -u, -v, ("pp", u, v, ed)))

        cur_edges = sorted(G.edges())
        cand_pinch = []
        for p_idx in range(k):
            px, py = pts[p_idx]
            for a, b in cur_edges:
                if p_idx == a or p_idx == b:
                    continue
                qx, qy, t_p, d_q = project_pt_seg(px, py, pts[a][0], pts[a][1], pts[b][0], pts[b][1])
                if 0.12 <= t_p <= 0.88 and 0.6 <= d_q <= 6.5:
                    g_est = min(pk_to_all[p_idx, a] + t_p * G[a][b]["km"],
                                pk_to_all[p_idx, b] + (1.0 - t_p) * G[a][b]["km"])
                    if g_est > 2.1 * d_q:
                        cand_pinch.append((round((g_est / d_q - 1.0) / (d_q ** 0.55), 8), -p_idx, -a, ("pe", p_idx, (a, b), (qx, qy), d_q)))

        cand_long.sort(reverse=True)
        cand_short.sort(reverse=True)
        cand_pinch.sort(reverse=True)

        eval_items, seen_keys = [], set()
        for lst, cap in ((cand_long, 12), (cand_short, 12), (cand_pinch, 8)):
            cnt = 0
            for _, _, _, item in lst:
                ikey = (item[0], item[1], item[2])
                if ikey not in seen_keys:
                    seen_keys.add(ikey)
                    eval_items.append(item)
                    cnt += 1
                    if cnt >= cap:
                        break

        best_sc, best_action = -1.0, None
        for item in eval_items:
            if item[0] == "pp":
                _, u, v, w = item
                pts_try, G_try = planarize_graph(pts, cur_edges + [(u, v)], n_protected=k)
                p_start, p_end = peaks[u], peaks[v]
                long_adj_bonus = 0.0
                for ep in (u, v):
                    if ep in G and G.degree(ep) == 2:
                        max_inc = max(G[ep][nb]["km"] for nb in G.neighbors(ep))
                        if max_inc > 7.0:
                            long_adj_bonus += 0.15 * (max_inc - 7.0)
            else:
                _, u, (a, b), q_xy, w = item
                pts_tmp = list(pts) + [q_xy]
                w_node = len(pts_tmp) - 1
                mod_e = [e for e in cur_edges if e != (a, b) and e != (b, a)] + [(a, w_node), (w_node, b), (u, w_node)]
                pts_try, G_try = planarize_graph(pts_tmp, mod_e, n_protected=k)
                p_start, p_end = peaks[u], np.array(q_xy, float)
                long_adj_bonus = 0.0

            ok_t, n_all, n_sub = check_2ec_and_detours(G_try, k, D_peaks, radii_order, 99.0, 99.0)
            if not ok_t:
                continue
            gain = (max(0.0, d_all - max_all) - max(0.0, n_all - max_all)) + \
                   (max(0.0, d_sub - max_sub) - max(0.0, n_sub - max_sub)) + \
                   0.22 * ((d_all - n_all) + (d_sub - n_sub))
            if gain <= 1e-6:
                continue
            m_sp = max(2, int(w / 0.35) + 1)
            spts = p_start + (p_end - p_start) * np.linspace(0.0, 1.0, m_sp)[:, None]
            cset = set()
            for nb in cell_tree.query_ball_point(spts, 1.0):
                cset.update(nb)
            psh = float(pops[list(cset)].sum() / tot_pop) if cset else 0.0
            eff_w = max(0.45 * w, w - 35.0 * psh - long_adj_bonus)
            sc = gain / eff_w
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_action = (pts_try, G_try)

        if best_action is None:
            break
        pts, G = clean_and_contract_graph(best_action[0], best_action[1], k, contract_collinear=True)

    def waste_key(e):
        u, v = e
        km = G[u][v]["km"]
        spts = sample_edges_points(pts, [(u, v)], step=0.25)
        cset = set()
        for nb in cell_tree.query_ball_point(spts, 1.0):
            cset.update(nb)
        psh = float(pops[list(cset)].sum() / tot_pop) if cset else 0.0
        return (-round(km - 18.0 * psh, 8), min(u, v), max(u, v))

    for _ in range(2):
        for u, v in sorted(G.edges(), key=waste_key):
            if not G.has_edge(u, v):
                continue
            km_uv = G[u][v]["km"]
            G.remove_edge(u, v)
            ok, da, ds = check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub)
            if not (ok and da <= max_all and ds <= max_sub):
                G.add_edge(u, v, km=km_uv)
        changed = True
        while changed:
            changed = False
            for node in sorted(list(G.nodes())):
                if node >= k and G.degree(node) <= 1:
                    G.remove_node(node)
                    changed = True
        pts, G = clean_and_contract_graph(pts, G, k, contract_collinear=True)

    for _ in range(2):
        swapped = False
        long_edges = sorted(
            [e for e in G.edges() if G[e[0]][e[1]]["km"] > 4.5],
            key=lambda e: (-round(G[e[0]][e[1]]["km"], 8), min(e), max(e)),
        )
        for a, b in long_edges:
            if not G.has_edge(a, b):
                continue
            old_km = G[a][b]["km"]
            G_rem = G.copy()
            G_rem.remove_edge(a, b)
            if not nx.is_connected(G_rem):
                continue
            H_rem = G_rem.copy()
            H_rem.remove_edges_from(nx.bridges(H_rem))
            comp = {u: cid for cid, c in enumerate(nx.connected_components(H_rem)) for u in sorted(c)}
            pk_comps = sorted({comp[p] for p in range(k)})
            main_c = max(pk_comps, key=lambda cid: (sum(1 for p in range(k) if comp[p] == cid), -cid))
            other_cs = [cid for cid in pk_comps if cid != main_c]
            if not other_cs or len(other_cs) > 2:
                continue
            dmat = cdist(np.array(pts, float), np.array(pts, float))
            rep_edges, rep_cost = [], 0.0
            for cid in other_cs:
                in_c = [u for u in sorted(G_rem.nodes()) if comp[u] == cid]
                out_c = [u for u in sorted(G_rem.nodes()) if comp[u] != cid]
                best_d, best_pair = 1e18, None
                for u_in in in_c:
                    for v_out in out_c:
                        if not G_rem.has_edge(u_in, v_out) and dmat[u_in, v_out] < best_d - 1e-9:
                            best_d = float(dmat[u_in, v_out])
                            best_pair = (u_in, v_out)
                if best_pair is None:
                    rep_cost = 1e18
                    break
                rep_edges.append(best_pair)
                rep_cost += best_d
            if rep_cost + 0.35 < old_km:
                pts_try, G_try = planarize_graph(pts, sorted(G_rem.edges()) + rep_edges, n_protected=k)
                ok_t, da_t, ds_t = check_2ec_and_detours(G_try, k, D_peaks, radii_order, max_all, max_sub)
                if ok_t and da_t <= max_all and ds_t <= max_sub:
                    pts, G = clean_and_contract_graph(pts_try, G_try, k, contract_collinear=True)
                    swapped = True
                    break
        if not swapped:
            break

    pts = list(pts)
    for _ in range(15):
        moved = False
        for u in range(k, len(pts)):
            if u not in G or G.degree(u) < 3:
                continue
            nbs = sorted(G.neighbors(u))
            ux, uy = pts[u]
            num_x = num_y = den = 0.0
            for v in nbs:
                vx, vy = pts[v]
                inv_d = 1.0 / max(1e-3, math.hypot(ux - vx, uy - vy))
                num_x += vx * inv_d
                num_y += vy * inv_d
                den += inv_d
            tx = float(np.clip(ux + 0.65 * (num_x / den - ux), -BOX_HALF, BOX_HALF))
            ty = float(np.clip(uy + 0.65 * (num_y / den - uy), -BOX_HALF, BOX_HALF))
            old_l = sum(G[u][v]["km"] for v in nbs)
            new_l = sum(math.hypot(tx - pts[v][0], ty - pts[v][1]) for v in nbs)
            if new_l + 1e-4 < old_l:
                old_pt = pts[u]
                pts[u] = (tx, ty)
                for v in nbs:
                    G[u][v]["km"] = math.dist(pts[u], pts[v])
                ok_t, da_t, ds_t = check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub)
                if ok_t and da_t <= max_all and ds_t <= max_sub:
                    G.nodes[u]["xy"] = pts[u]
                    moved = True
                else:
                    pts[u] = old_pt
                    for v in nbs:
                        G[u][v]["km"] = math.dist(pts[u], pts[v])
        if not moved:
            break

    return pts, G


def generate_candidate_backbones(peaks, people, max_all, max_sub):
    """Generate distinct polished 2-EC spanner backbones across Orbital-Ear, TSP, Flower, and Greedy-Spanner families."""
    k = len(peaks)
    if k == 0:
        return [([], nx.Graph())]
    if k == 1:
        G = nx.Graph()
        G.add_node(0, xy=(float(peaks[0, 0]), float(peaks[0, 1])))
        return [([(float(peaks[0, 0]), float(peaks[0, 1]))], G)]
    if k == 2:
        pts = [(float(peaks[0, 0]), float(peaks[0, 1])), (float(peaks[1, 0]), float(peaks[1, 1]))]
        mid = (
            float(np.clip(0.5 * (pts[0][0] + pts[1][0]) + 0.5, -BOX_HALF, BOX_HALF)),
            float(np.clip(0.5 * (pts[0][1] + pts[1][1]) + 0.5, -BOX_HALF, BOX_HALF)),
        )
        pts.append(mid)
        G = nx.Graph()
        for i, p in enumerate(pts):
            G.add_node(i, xy=p)
        for u, v in ((0, 1), (1, 2), (2, 0)):
            G.add_edge(u, v, km=math.dist(pts[u], pts[v]))
        return [(pts, G)]

    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cell_tree = cKDTree(X)

    def eval_bb(pts_p, G_p):
        km_b = sum(d["km"] for _, _, d in G_p.edges(data=True))
        sp_b = sample_edges_points(pts_p, sorted(G_p.edges()), 0.05)
        pn_b = float(pops[cell_tree.query_ball_point(sp_b, 1.0) if False else (cKDTree(sp_b).query(X)[0] <= 1.0)].sum() / tot_pop)
        return km_b - 65.0 * pn_b

    # Family 1: Whitney Multi-Gate Orbital-Core Ear Spanner (3 complementary core/ear configs)
    orb_cands = []
    for cf, es in ((0.28, 12), (0.40, 8), (0.52, 8)):
        pts_s, G_s = seed_orbital_ear_spanner(peaks, people, core_frac=cf, max_ear_size=es, alpha=1.06)
        pts_p, G_p = polish_2ec_backbone(peaks, people, pts_s, G_s, max_all, max_sub)
        orb_cands.append((eval_bb(pts_p, G_p), pts_p, G_p))
    orb_cands.sort(key=lambda item: item[0])

    # Family 2: TSP (Euclidean & Pop-Aware)
    tsp_cands = []
    for pw in (0.0, 0.14):
        tour = solve_pop_aware_tsp(peaks, people, pop_weight=pw)
        pts_s, G_s = planarize_graph(peaks, [(tour[i], tour[(i + 1) % k]) for i in range(k)], n_protected=k)
        pts_p, G_p = polish_2ec_backbone(peaks, people, pts_s, G_s, max_all, max_sub)
        tsp_cands.append((eval_bb(pts_p, G_p), pts_p, G_p))
    tsp_cands.sort(key=lambda item: item[0])

    # Family 3: Clarke-Wright Radial Flower
    hub_c = int(np.argmin(np.hypot(peaks[:, 0] - peaks[:, 0].mean(), peaks[:, 1] - peaks[:, 1].mean())))
    pts_f, G_f = seed_clarke_wright_flower(peaks, hub_c, max_petal_size=16, alpha=1.12)
    pts_fp, G_fp = polish_2ec_backbone(peaks, people, pts_f, G_f, max_all, max_sub)
    flw_best = (eval_bb(pts_fp, G_fp), pts_fp, G_fp)

    # Family 4: Live-Planarized Althofer Greedy t-Spanner
    pts_g, G_g = seed_live_planar_spanner(peaks, people, t_factor=2.40)
    pts_gp, G_gp = polish_2ec_backbone(peaks, people, pts_g, G_g, max_all, max_sub)
    grd_best = (eval_bb(pts_gp, G_gp), pts_gp, G_gp)

    winners = sorted([orb_cands[0], tsp_cands[0], flw_best, grd_best], key=lambda item: item[0])
    return [(pts_w, G_w) for _, pts_w, G_w in winners[:2]]


def sequential_repulsive_route_backbone(pts, G, k, people, km_per_unit_pn, max_all, max_sub):
    """Route backbone segments >= 2.2 km through uncovered dense pockets via layered Viterbi DP."""
    pts = list(pts)
    G = G.copy()
    if k <= 2 or len(people) == 0:
        return pts, G

    D_peaks = cdist(pts[:k], pts[:k])
    radii_order = np.argsort(np.hypot(np.array(pts[:k])[:, 0], np.array(pts[:k])[:, 1]), kind="stable")
    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cell_tree = cKDTree(X)

    ec = {}
    cnt = np.zeros(len(X), dtype=np.int32)
    for u, v in sorted(G.edges()):
        key = (min(u, v), max(u, v))
        sp = sample_edges_points(pts, [(u, v)], 0.05)
        cset = set()
        for nb in cell_tree.query_ball_point(sp, 1.0):
            cset.update(nb)
        arr_c = np.array(sorted(cset), dtype=np.int32)
        ec[key] = arr_c
        if len(arr_c) > 0:
            cnt[arr_c] += 1

    orig_edges = sorted(G.edges(), key=lambda e: (-round(G[e[0]][e[1]]["km"], 8), min(e), max(e)))
    offsets = np.array([-1.8, -1.35, -0.90, -0.45, 0.0, 0.45, 0.90, 1.35, 1.80])
    min_gain_per_km = tot_pop / max(110.0, 0.85 * km_per_unit_pn)
    km_per_pop = 1.0 / max(1.0, min_gain_per_km)

    for u, v in orig_edges:
        if not G.has_edge(u, v):
            continue
        p = np.array(pts[u], float)
        q = np.array(pts[v], float)
        L = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        if L < 2.2:
            continue

        key = (min(u, v), max(u, v))
        old_ac = ec[key]
        if len(old_ac) > 0:
            cnt[old_ac] -= 1
        straight_pop = float(pops[old_ac[cnt[old_ac] == 0]].sum()) if len(old_ac) > 0 else 0.0

        S = min(5, max(1, int(round(L / 2.4)) - 1))
        tang = (q - p) / L
        norm = np.array([-tang[1], tang[0]])

        layers = [[p]]
        for s in range(1, S + 1):
            base = p + (s / (S + 1.0)) * (q - p)
            scale = min(1.0, 0.42 * L / 2.2)
            layers.append([np.clip(base + (off * scale) * norm, -BOX_HALF, BOX_HALF) for off in offsets])
        layers.append([q])

        dp_cost = [np.zeros(1)]
        dp_parent = []
        for s in range(len(layers) - 1):
            cur_l, nxt_l = layers[s], layers[s + 1]
            nxt_cost = np.full(len(nxt_l), 1e18)
            nxt_par = np.zeros(len(nxt_l), dtype=np.int32)
            for j, q_pt in enumerate(nxt_l):
                for i, p_pt in enumerate(cur_l):
                    seg_d = float(np.hypot(q_pt[0] - p_pt[0], q_pt[1] - p_pt[1]))
                    mid_pt = 0.5 * (p_pt + q_pt)
                    q3_pt = 0.25 * p_pt + 0.75 * q_pt
                    cset = set()
                    for nb in cell_tree.query_ball_point([mid_pt, q3_pt], 0.98):
                        for ci in nb:
                            if cnt[ci] == 0:
                                cset.add(ci)
                    pop_g = float(pops[list(cset)].sum()) if cset else 0.0
                    val = dp_cost[s][i] + seg_d - 0.80 * km_per_pop * pop_g
                    if val < nxt_cost[j] - 1e-12:
                        nxt_cost[j] = val
                        nxt_par[j] = i
            dp_cost.append(nxt_cost)
            dp_parent.append(nxt_par)

        cur_idx = 0
        chain_xy = [q]
        for s in range(len(layers) - 2, -1, -1):
            cur_idx = int(dp_parent[s][cur_idx])
            chain_xy.append(layers[s][cur_idx])
        chain_xy.reverse()

        new_L = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(chain_xy, chain_xy[1:]))
        extra_km = new_L - L
        if extra_km <= 0.015 or new_L > 1.15 * L:
            if len(old_ac) > 0:
                cnt[old_ac] += 1
            continue

        spts_list = []
        for a, b in zip(chain_xy, chain_xy[1:]):
            d_ab = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            m_ab = max(2, int(d_ab / 0.05) + 1)
            spts_list.append(a + (b - a) * np.linspace(0.0, 1.0, m_ab)[:, None])
        cset_new = set()
        for nb in cell_tree.query_ball_point(np.vstack(spts_list), 1.0):
            cset_new.update(nb)
        arr_new = np.array(sorted(cset_new), dtype=np.int32)
        routed_pop = float(pops[arr_new[cnt[arr_new] == 0]].sum()) if len(arr_new) > 0 else 0.0
        net_pop_gain = routed_pop - straight_pop

        if net_pop_gain > 0.0 and (net_pop_gain / extra_km) >= min_gain_per_km:
            G.remove_edge(u, v)
            added_nodes, new_edges_added = [], []
            prev_n = u
            for wp in chain_xy[1:-1]:
                wn = len(pts)
                pts.append((float(wp[0]), float(wp[1])))
                G.add_node(wn, xy=pts[wn])
                added_nodes.append(wn)
                G.add_edge(prev_n, wn, km=math.dist(pts[prev_n], pts[wn]))
                new_edges_added.append((prev_n, wn))
                prev_n = wn
            G.add_edge(prev_n, v, km=math.dist(pts[prev_n], pts[v]))
            new_edges_added.append((prev_n, v))

            ok_t, da_t, ds_t = check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub)
            if ok_t and da_t <= max_all and ds_t <= max_sub:
                del ec[key]
                for a_n, b_n in new_edges_added:
                    k_sub = (min(a_n, b_n), max(a_n, b_n))
                    sp_s = sample_edges_points(pts, [(a_n, b_n)], 0.05)
                    cs_s = set()
                    for nb in cell_tree.query_ball_point(sp_s, 1.0):
                        cs_s.update(nb)
                    ac_s = np.array(sorted(cs_s), dtype=np.int32)
                    ec[k_sub] = ac_s
                    if len(ac_s) > 0:
                        cnt[ac_s] += 1
            else:
                for a_n, b_n in new_edges_added:
                    if G.has_edge(a_n, b_n):
                        G.remove_edge(a_n, b_n)
                for wn in reversed(added_nodes):
                    G.remove_node(wn)
                    pts.pop()
                G.add_edge(u, v, km=L)
                if len(old_ac) > 0:
                    cnt[old_ac] += 1
        else:
            if len(old_ac) > 0:
                cnt[old_ac] += 1

    return pts, G


def precompute_anchor_grid(people):
    """Build 0.5-km candidate target lattice + CSR 1-km ball matrix for sub-millisecond spur scoring."""
    X = people[:, :2]
    cell_tree = cKDTree(X)
    gx = np.round(X[:, 0] * 2.0) / 2.0
    gy = np.round(X[:, 1] * 2.0) / 2.0
    shifts = ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))
    cand_set = set()
    for dx, dy in shifts:
        xs = np.clip(gx + dx, -BOX_HALF, BOX_HALF)
        ys = np.clip(gy + dy, -BOX_HALF, BOX_HALF)
        for x, y in zip(xs, ys):
            cand_set.add((float(x), float(y)))
    cand_pts = np.array(sorted(cand_set), dtype=np.float64)
    cand_nbs = cell_tree.query_ball_point(cand_pts, 0.995)
    keep = [len(nb) > 0 for nb in cand_nbs]
    cand_pts = cand_pts[keep]
    cand_nbs = [nb for nb in cand_nbs if len(nb) > 0]
    rows_i, cols_j = [], []
    for i, nb in enumerate(cand_nbs):
        rows_i.extend([i] * len(nb))
        cols_j.extend(nb)
    a_disk = csr_matrix((np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_j)), shape=(len(cand_pts), len(X)))
    return cand_pts, a_disk, cell_tree


def point_to_segments_nearest(targets, seg_p, seg_q):
    """Vectorized exact perpendicular projection of target points onto all active track segments."""
    dseg = seg_q - seg_p
    l2 = np.sum(dseg * dseg, axis=1)
    l2_safe = np.where(l2 < 1e-12, 1.0, l2)
    diff = targets[:, None, :] - seg_p[None, :, :]
    t = np.clip(np.sum(diff * dseg[None, :, :], axis=2) / l2_safe[None, :], 0.0, 1.0)
    proj = seg_p[None, :, :] + t[:, :, None] * dseg[None, :, :]
    dist = np.hypot(targets[:, None, 0] - proj[:, :, 0], targets[:, None, 1] - proj[:, :, 1])
    best_e = np.argmin(dist, axis=1)
    ar = np.arange(len(targets))
    return best_e, proj[ar, best_e], t[ar, best_e], dist[ar, best_e]


def grow_steiner_spurs(pts, G, people, target_pn, grid_cache, k_peaks=0):
    """Grow capsule-trimmed 1-, 2-, and 3-segment ridge-following suburban metro spurs,
    plus direct branch-tip continuations so parallel belts form sweeping lines instead of comb teeth."""
    pts = list(pts)
    G = G.copy()
    if len(people) == 0 or G.number_of_edges() == 0:
        return pts, G

    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cand_pts, a_disk, cell_tree = grid_cache
    cand_tree = cKDTree(cand_pts)

    spts_all = sample_edges_points(pts, sorted(G.edges()), step=0.05)
    covered = cKDTree(spts_all).query(X)[0] <= 1.0
    cur_pop = float(pops[covered].sum())

    def eval_polyline_gain(chain_xy):
        tot_L = 0.0
        sp_parts = []
        for a_pt, b_pt in zip(chain_xy, chain_xy[1:]):
            d_seg = float(np.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]))
            if d_seg < 0.08:
                return 0.0, [], 0.0
            tot_L += d_seg
            m = max(2, int(d_seg / 0.05) + 1)
            sp_parts.append(a_pt + (b_pt - a_pt) * np.linspace(0.0, 1.0, m)[:, None])
        cov_set = set()
        for nb in cell_tree.query_ball_point(np.vstack(sp_parts), 1.0):
            for ci in nb:
                if not covered[ci]:
                    cov_set.add(ci)
        if not cov_set:
            return tot_L, [], 0.0
        cov_idx = sorted(cov_set)
        return tot_L, cov_idx, float(pops[cov_idx].sum())

    for _ in range(550):
        if cur_pop / tot_pop >= target_pn:
            break
        rem_pops = np.where(covered, 0.0, pops)
        disk_gains = a_disk @ rem_pops
        if disk_gains.max() <= 0.0:
            break

        edges_list = sorted(G.edges())
        seg_p = np.array([pts[u] for u, _ in edges_list], dtype=np.float64)
        seg_q = np.array([pts[v] for _, v in edges_list], dtype=np.float64)

        top_abs = np.argsort(-disk_gains, kind="stable")[:140]
        top_abs = top_abs[disk_gains[top_abs] > 0.0]
        be, bproj, _, bdist = point_to_segments_nearest(cand_pts[top_abs], seg_p, seg_q)

        # Active non-peak degree-1 leaf tips (so existing metro lines can extend lengthwise without new stems!)
        leaf_nodes = [u for u in sorted(G.nodes()) if u >= k_peaks and G.degree(u) == 1]
        leaf_xy = np.array([pts[u] for u in leaf_nodes], dtype=np.float64) if leaf_nodes else None

        heur = disk_gains[top_abs] / np.maximum(0.26, bdist)
        eval_order = np.argsort(-heur, kind="stable")[:40]

        best_ratio = -1.0
        best_choice = None  # ("seg", e_idx, proj_xy, wps, cov_idx, gain) or ("node", node_id, wps, cov_idx, gain)

        for rank_i, idx_local in enumerate(eval_order):
            c_idx = int(top_abs[idx_local])
            target_xy = cand_pts[c_idx]
            proj_xy = bproj[idx_local]
            full_d = float(bdist[idx_local])
            if full_d >= 0.08:
                direction = (target_xy - proj_xy) / full_d
                # 1) Capsule-trimmed single-segment rays
                test_lens = sorted({round(x, 3) for x in (
                    max(0.18, full_d - 0.92),
                    max(0.24, full_d - 0.60),
                    max(0.30, full_d - 0.25),
                    full_d,
                    min(full_d + 0.75, 9.0),
                    min(full_d + 1.55, 10.0),
                ) if x >= 0.16})
                for L in test_lens:
                    tip_xy = np.clip(proj_xy + direction * L, -BOX_HALF, BOX_HALF)
                    tot_L, cov_idx, gain = eval_polyline_gain([proj_xy, tip_xy])
                    if cov_idx and (gain / tot_L) > best_ratio + 1e-9:
                        best_ratio = gain / tot_L
                        best_choice = ("seg", int(be[idx_local]), proj_xy, [tip_xy], cov_idx, gain)

                # 2) 2-segment & 3-segment ridge-following suburban metro chain!
                if 0.70 <= full_d <= 5.0 and rank_i < 16:
                    w1_xy = np.clip(proj_xy + direction * max(0.45, full_d - 0.10), -BOX_HALF, BOX_HALF)
                    nb1 = cand_tree.query_ball_point(w1_xy, 2.8)
                    if nb1:
                        nb1_arr = np.array(nb1, dtype=np.int32)
                        d1 = np.hypot(cand_pts[nb1_arr, 0] - w1_xy[0], cand_pts[nb1_arr, 1] - w1_xy[1])
                        val1 = nb1_arr[d1 >= 1.30]
                        if len(val1) > 0:
                            # Pick top 2 ridge directions from w1_xy
                            top2_idx = val1[np.argsort(-disk_gains[val1], kind="stable")[:2]]
                            for a2 in top2_idx:
                                dir2 = cand_pts[int(a2)] - w1_xy
                                d2_full = float(np.hypot(dir2[0], dir2[1]))
                                if d2_full <= 0.2:
                                    continue
                                tip2_trim = np.clip(w1_xy + (dir2 / d2_full) * max(0.40, d2_full - 0.84), -BOX_HALF, BOX_HALF)
                                tot_L2, cov_idx2, gain2 = eval_polyline_gain([proj_xy, w1_xy, tip2_trim])
                                if cov_idx2 and (gain2 / tot_L2) > best_ratio + 1e-9:
                                    best_ratio = gain2 / tot_L2
                                    best_choice = ("seg", int(be[idx_local]), proj_xy, [w1_xy, tip2_trim], cov_idx2, gain2)

                                # 3rd hop along the ridge for major suburban belts!
                                if rank_i < 8:
                                    w2_xy = np.clip(w1_xy + (dir2 / d2_full) * max(0.80, d2_full - 0.10), -BOX_HALF, BOX_HALF)
                                    nb2 = cand_tree.query_ball_point(w2_xy, 2.8)
                                    if nb2:
                                        nb2_arr = np.array(nb2, dtype=np.int32)
                                        d2_step = np.hypot(cand_pts[nb2_arr, 0] - w2_xy[0], cand_pts[nb2_arr, 1] - w2_xy[1])
                                        d_back = np.hypot(cand_pts[nb2_arr, 0] - w1_xy[0], cand_pts[nb2_arr, 1] - w1_xy[1])
                                        # Ensure forward progression (don't fold back onto w1!)
                                        val2 = nb2_arr[(d2_step >= 1.30) & (d_back >= 2.0)]
                                        if len(val2) > 0:
                                            a3 = int(val2[int(np.argmax(disk_gains[val2]))])
                                            dir3 = cand_pts[a3] - w2_xy
                                            d3_full = float(np.hypot(dir3[0], dir3[1]))
                                            if d3_full > 0.2:
                                                tip3_trim = np.clip(w2_xy + (dir3 / d3_full) * max(0.40, d3_full - 0.85), -BOX_HALF, BOX_HALF)
                                                tot_L3, cov_idx3, gain3 = eval_polyline_gain([proj_xy, w1_xy, w2_xy, tip3_trim])
                                                if cov_idx3 and (gain3 / tot_L3) > best_ratio + 1e-9:
                                                    best_ratio = gain3 / tot_L3
                                                    best_choice = ("seg", int(be[idx_local]), proj_xy, [w1_xy, w2_xy, tip3_trim], cov_idx3, gain3)

            # 3) Direct leaf-tip extension (extend nearest existing spur tip to target_xy without a new perpendicular stem!)
            if leaf_xy is not None and rank_i < 24:
                d_leaves = np.hypot(leaf_xy[:, 0] - target_xy[0], leaf_xy[:, 1] - target_xy[1])
                min_li = int(np.argmin(d_leaves))
                dl = float(d_leaves[min_li])
                if 0.45 <= dl <= 4.2:
                    l_node = leaf_nodes[min_li]
                    l_pt = leaf_xy[min_li]
                    ldir = (target_xy - l_pt) / dl
                    for ext_L in (max(0.25, dl - 0.85), max(0.35, dl - 0.35), dl):
                        ext_tip = np.clip(l_pt + ldir * ext_L, -BOX_HALF, BOX_HALF)
                        tot_Le, cov_idxe, gaine = eval_polyline_gain([l_pt, ext_tip])
                        if cov_idxe and (gaine / tot_Le) > best_ratio + 1e-9:
                            best_ratio = gaine / tot_Le
                            best_choice = ("node", l_node, [ext_tip], cov_idxe, gaine)

        if best_choice is None:
            break

        if best_choice[0] == "seg":
            _, e_idx, proj_xy, wps, cov_idx, gain = best_choice
            u_e, v_e = edges_list[e_idx]
            if math.hypot(proj_xy[0] - pts[u_e][0], proj_xy[1] - pts[u_e][1]) <= 0.05:
                prev_node = u_e
            elif math.hypot(proj_xy[0] - pts[v_e][0], proj_xy[1] - pts[v_e][1]) <= 0.05:
                prev_node = v_e
            else:
                G.remove_edge(u_e, v_e)
                prev_node = len(pts)
                pts.append((float(proj_xy[0]), float(proj_xy[1])))
                G.add_node(prev_node, xy=pts[prev_node])
                G.add_edge(u_e, prev_node, km=math.dist(pts[u_e], pts[prev_node]))
                G.add_edge(prev_node, v_e, km=math.dist(pts[prev_node], pts[v_e]))
        else:
            _, prev_node, wps, cov_idx, gain = best_choice

        for wp in wps:
            nxt_node = len(pts)
            pts.append((float(wp[0]), float(wp[1])))
            G.add_node(nxt_node, xy=pts[nxt_node])
            G.add_edge(prev_node, nxt_node, km=math.dist(pts[prev_node], pts[nxt_node]))
            prev_node = nxt_node

        covered[cov_idx] = True
        cur_pop += gain

    return pts, G


def compress_and_polish_network(pts, G, k, people, target_pn, max_all, max_sub):
    """Stage C: Spur-assisted ear swaps, pruning, Fermat 120-deg junction relaxation,
    superseded degree-2 bend straightening, and fine leaf-tip retraction."""
    pts = list(pts)
    G = G.copy()
    if k <= 1 or len(people) == 0:
        return pts, G

    D_peaks = cdist(pts[:k], pts[:k])
    radii_order = np.argsort(np.hypot(np.array(pts[:k])[:, 0], np.array(pts[:k])[:, 1]), kind="stable")
    X = people[:, :2]
    pops = people[:, 2]
    tot_pop = max(1.0, float(pops.sum()))
    cell_tree = cKDTree(X)

    for _ in range(3):
        swapped = False
        long_edges = sorted(
            [e for e in G.edges() if G[e[0]][e[1]]["km"] > 4.5],
            key=lambda e: (-round(G[e[0]][e[1]]["km"], 8), min(e), max(e)),
        )
        for a, b in long_edges:
            if not G.has_edge(a, b):
                continue
            old_km = G[a][b]["km"]
            G_rem = G.copy()
            G_rem.remove_edge(a, b)
            if 0 not in G_rem:
                continue
            comp0 = nx.node_connected_component(G_rem, 0)
            if not all(p in comp0 for p in range(k)):
                continue
            H_rem = G_rem.subgraph(comp0).copy()
            bridges_rem = list(nx.bridges(H_rem))
            H_no_b = H_rem.copy()
            H_no_b.remove_edges_from(bridges_rem)
            comp = {u: cid for cid, c in enumerate(nx.connected_components(H_no_b)) for u in sorted(c)}
            pk_comps = sorted({comp[p] for p in range(k)})
            if len(pk_comps) == 1:
                rep_edges, rep_cost = [], 0.0
            else:
                BT = nx.Graph()
                for ue, ve in bridges_rem:
                    BT.add_edge(comp[ue], comp[ve])
                main_c = max(pk_comps, key=lambda cid: (sum(1 for p in range(k) if comp[p] == cid), -cid))
                other_pk_cs = [cid for cid in pk_comps if cid != main_c]
                if len(other_pk_cs) > 2:
                    continue
                bt_paths = dict(nx.all_pairs_shortest_path(BT)) if BT.number_of_nodes() > 0 else {}
                dmat = cdist(np.array(pts, float), np.array(pts, float))
                rep_edges, rep_cost = [], 0.0
                nodes_c0 = sorted(comp0)
                for cid in other_pk_cs:
                    side_in = [
                        u for u in nodes_c0
                        if comp[u] == cid or (comp[u] in bt_paths and main_c in bt_paths[comp[u]] and cid in bt_paths[comp[u]][main_c])
                    ]
                    in_set = set(side_in)
                    side_out = [u for u in nodes_c0 if u not in in_set]
                    if not side_in or not side_out:
                        rep_cost = 1e18
                        break
                    sub_d = dmat[np.ix_(side_in, side_out)]
                    idx_m = int(np.argmin(sub_d))
                    i_in, i_out = idx_m // len(side_out), idx_m % len(side_out)
                    up, vp = side_in[i_in], side_out[i_out]
                    if G_rem.has_edge(up, vp):
                        rep_cost = 1e18
                        break
                    rep_edges.append((up, vp))
                    rep_cost += float(sub_d[i_in, i_out])

            if rep_cost + 0.40 < old_km:
                pts_try, G_try = planarize_graph(pts, sorted(G_rem.edges()) + rep_edges, n_protected=k)
                ok_t, da_t, ds_t = check_2ec_and_detours(G_try, k, D_peaks, radii_order, max_all, max_sub)
                if ok_t and da_t <= max_all and ds_t <= max_sub:
                    spts = sample_edges_points(pts_try, sorted(G_try.edges()), 0.05)
                    pn_new = float(pops[cKDTree(spts).query(X)[0] <= 1.0].sum() / tot_pop)
                    if pn_new >= target_pn:
                        pts, G = pts_try, G_try
                        swapped = True
                        break
        if not swapped:
            break

    def build_edge_cover_map(G_curr):
        ec = {}
        cnt = np.zeros(len(X), dtype=np.int32)
        for u, v in sorted(G_curr.edges()):
            key = (min(u, v), max(u, v))
            spts = sample_edges_points(pts, [(u, v)], step=0.05)
            cset = set()
            for nb in cell_tree.query_ball_point(spts, 1.0):
                cset.update(nb)
            arr_c = np.array(sorted(cset), dtype=np.int32)
            ec[key] = arr_c
            if len(arr_c) > 0:
                cnt[arr_c] += 1
        return ec, cnt

    edge_cells, cell_cnt = build_edge_cover_map(G)
    for u, v in sorted(G.edges(), key=lambda e: (-round(G[e[0]][e[1]]["km"], 8), min(e), max(e))):
        if not G.has_edge(u, v):
            continue
        key = (min(u, v), max(u, v))
        km_uv = G[u][v]["km"]
        G.remove_edge(u, v)
        comp0 = nx.node_connected_component(G, 0)
        if not all(p in comp0 for p in range(k)):
            G.add_edge(u, v, km=km_uv)
            continue
        lost_keys = [key]
        if len(comp0) < G.number_of_nodes():
            for a, b in sorted(G.edges()):
                if a not in comp0:
                    lost_keys.append((min(a, b), max(a, b)))
        for lk in lost_keys:
            ac = edge_cells[lk]
            if len(ac) > 0:
                cell_cnt[ac] -= 1
        new_pn = float(pops[cell_cnt > 0].sum() / tot_pop)
        ok, da, ds = (check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub)
                      if new_pn >= target_pn else (False, 999.0, 999.0))
        if ok and da <= max_all and ds <= max_sub:
            for node in list(G.nodes()):
                if node not in comp0:
                    G.remove_node(node)
        else:
            for lk in lost_keys:
                ac = edge_cells[lk]
                if len(ac) > 0:
                    cell_cnt[ac] += 1
            G.add_edge(u, v, km=km_uv)

    edge_cells, cell_cnt = build_edge_cover_map(G)
    for step_frac in (0.50, 0.28):
        for u in sorted(list(G.nodes())):
            if u < k or u not in G or G.degree(u) not in (2, 3):
                continue
            nbs = sorted(G.neighbors(u))
            ux, uy = pts[u]
            if len(nbs) == 2:
                tx = float(np.clip(ux + step_frac * (0.5 * (pts[nbs[0]][0] + pts[nbs[1]][0]) - ux), -BOX_HALF, BOX_HALF))
                ty = float(np.clip(uy + step_frac * (0.5 * (pts[nbs[0]][1] + pts[nbs[1]][1]) - uy), -BOX_HALF, BOX_HALF))
            else:
                num_x = num_y = den = 0.0
                for v in nbs:
                    vx, vy = pts[v]
                    inv_d = 1.0 / max(1e-3, math.hypot(ux - vx, uy - vy))
                    num_x += vx * inv_d
                    num_y += vy * inv_d
                    den += inv_d
                tx = float(np.clip(ux + step_frac * (num_x / den - ux), -BOX_HALF, BOX_HALF))
                ty = float(np.clip(uy + step_frac * (num_y / den - uy), -BOX_HALF, BOX_HALF))

            old_l = sum(G[u][v]["km"] for v in nbs)
            new_l = sum(math.hypot(tx - pts[v][0], ty - pts[v][1]) for v in nbs)
            if new_l + 0.012 >= old_l:
                continue

            inc_keys = [(min(u, v), max(u, v)) for v in nbs]
            for ik in inc_keys:
                ac = edge_cells[ik]
                if len(ac) > 0:
                    cell_cnt[ac] -= 1

            old_pt = pts[u]
            pts[u] = (tx, ty)
            new_acs = {}
            for v, ik in zip(nbs, inc_keys):
                spts = sample_edges_points(pts, [(u, v)], 0.05)
                cset = set()
                for nb in cell_tree.query_ball_point(spts, 1.0):
                    cset.update(nb)
                ac_new = np.array(sorted(cset), dtype=np.int32)
                new_acs[ik] = ac_new
                if len(ac_new) > 0:
                    cell_cnt[ac_new] += 1

            new_pn = float(pops[cell_cnt > 0].sum() / tot_pop)
            accepted = False
            if new_pn >= target_pn:
                for v in nbs:
                    G[u][v]["km"] = math.dist(pts[u], pts[v])
                ok_t, da_t, ds_t = check_2ec_and_detours(G, k, D_peaks, radii_order, max_all, max_sub)
                if ok_t and da_t <= max_all and ds_t <= max_sub:
                    G.nodes[u]["xy"] = pts[u]
                    for ik, ac_new in new_acs.items():
                        edge_cells[ik] = ac_new
                    accepted = True

            if not accepted:
                for ik, ac_new in new_acs.items():
                    if len(ac_new) > 0:
                        cell_cnt[ac_new] -= 1
                pts[u] = old_pt
                for v, ik in zip(nbs, inc_keys):
                    G[u][v]["km"] = math.dist(pts[u], pts[v])
                    ac_old = edge_cells[ik]
                    if len(ac_old) > 0:
                        cell_cnt[ac_old] += 1

    for _ in range(2):
        edge_cells, cell_cnt = build_edge_cover_map(G)
        leaves = [u for u in sorted(G.nodes()) if u >= k and G.degree(u) == 1]
        for leaf in leaves:
            if leaf not in G or G.degree(leaf) != 1:
                continue
            parent = next(iter(G.neighbors(leaf)))
            key = (min(leaf, parent), max(leaf, parent))
            old_ac = edge_cells[key]
            if len(old_ac) > 0:
                cell_cnt[old_ac] -= 1

            base_cov_pop = float(pops[cell_cnt > 0].sum())
            if base_cov_pop / tot_pop >= target_pn:
                G.remove_node(leaf)
                continue

            p_xy = np.array(pts[parent], dtype=np.float64)
            l_xy = np.array(pts[leaf], dtype=np.float64)
            best_ac = None
            for f in (0.06, 0.14, 0.22, 0.30, 0.38, 0.46, 0.55, 0.65, 0.75, 0.85, 0.93):
                cand_tip = np.clip(p_xy + f * (l_xy - p_xy), -BOX_HALF, BOX_HALF)
                d_cand = float(np.hypot(cand_tip[0] - p_xy[0], cand_tip[1] - p_xy[1]))
                if d_cand < 0.04:
                    continue
                m = max(2, int(d_cand / 0.05) + 1)
                spts = p_xy + (cand_tip - p_xy) * np.linspace(0.0, 1.0, m)[:, None]
                cset = set()
                for nb in cell_tree.query_ball_point(spts, 1.0):
                    cset.update(nb)
                arr_new = np.array(sorted(cset), dtype=np.int32)
                extra = float(pops[arr_new[cell_cnt[arr_new] == 0]].sum()) if len(arr_new) > 0 else 0.0
                if (base_cov_pop + extra) / tot_pop >= target_pn:
                    best_ac = (cand_tip, arr_new, d_cand)
                    break

            if best_ac is not None:
                cand_tip, arr_new, d_cand = best_ac
                pts[leaf] = (float(cand_tip[0]), float(cand_tip[1]))
                G.nodes[leaf]["xy"] = pts[leaf]
                G[parent][leaf]["km"] = d_cand
                edge_cells[key] = arr_new
                if len(arr_new) > 0:
                    cell_cnt[arr_new] += 1
            else:
                if len(old_ac) > 0:
                    cell_cnt[old_ac] += 1

    pts, G = clean_and_contract_graph(pts, G, k, contract_collinear=True)
    return pts, G


def design_network(city):
    """End-to-end deterministic geometric railway network synthesis."""
    raw_peaks = city["peaks"]
    peaks = np.asarray(raw_peaks, dtype=np.float64)
    people = np.asarray(city["people"], dtype=np.float64)
    k = len(peaks)

    target_pn, target_det, km_per_unit_pn = estimate_targets(people, peaks)
    max_all = target_det
    max_sub = target_det - 0.010
    grid_cache = precompute_anchor_grid(people)

    backbones = generate_candidate_backbones(peaks, people, max_all=max_all, max_sub=max_sub)

    best_pts, best_G = None, None
    best_total_km = 1e18

    for pts_a, G_a in backbones:
        pts, G = sequential_repulsive_route_backbone(
            pts_a, G_a, k, people, km_per_unit_pn, max_all=max_all + 0.008, max_sub=max_sub + 0.008
        )
        pts, G = grow_steiner_spurs(pts, G, people, min(0.98, target_pn + 0.0014), grid_cache, k_peaks=k)
        pts, G = compress_and_polish_network(
            pts, G, k, people, min(0.98, target_pn + 0.0008), max_all=max_all + 0.008, max_sub=max_sub + 0.008
        )
        tot_km = sum(d["km"] for _, _, d in G.edges(data=True))
        if tot_km < best_total_km - 1e-6:
            best_total_km = tot_km
            best_pts, best_G = pts, G

    nodes_out = []
    for idx, p in enumerate(best_pts):
        if idx < k:
            nodes_out.append([float(raw_peaks[idx][0]), float(raw_peaks[idx][1])])
        else:
            nodes_out.append([round(float(np.clip(p[0], -BOX_HALF, BOX_HALF)), 5),
                              round(float(np.clip(p[1], -BOX_HALF, BOX_HALF)), 5)])

    links_out = [[int(u), int(v)] for u, v in sorted((min(a, b), max(a, b)) for a, b in best_G.edges() if a != b)]
    return {"nodes": nodes_out, "links": links_out, "peaks": list(range(k))}


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python entry.py city.json network.json")
    with open(sys.argv[1], "r", encoding="utf-8") as f_in:
        city = json.load(f_in)
    net = design_network(city)
    with open(sys.argv[2], "w", encoding="utf-8") as f_out:
        json.dump(net, f_out)


if __name__ == "__main__":
    main()
