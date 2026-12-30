"""entry.py - railway from people + peaks only.

Recipe: (1) a thin two-edge-connected backbone over the peaks: minimum spanning tree, then
chords that cover the most bridge length per km until no bridge is left, then chords that cut
the mean detour to DET_TARGET, then drop every backbone edge that is not needed;
(2) a coverage layer: greedy short segments between dense people-cells, picked by people
gained per km, until PN_TARGET of the people are within 1 km of track; every piece is joined
to the backbone by its cheapest link; leaf segments that add nothing are dropped.
Deterministic: no randomness, no clocks, fixed scan order.
"""
import json
import math
import sys

import numpy as np
import networkx as nx
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.optimize import milp, LinearConstraint, Bounds

PN_TARGET = 0.74      # share of people within 1 km of track we want
DET_TARGET = 1.36     # mean network/straight distance over peak pairs
RADIUS = 3.0          # longest coverage segment (km)
STEP = 0.25           # sampling step along a segment (km)


def seg_cells(tree, a, b):
    m = max(2, int(math.dist(a, b) / STEP) + 1)
    pts = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * np.linspace(0, 1, m)[:, None]
    s = set()
    for ix in tree.query_ball_point(pts, 1.0):
        s.update(ix)
    return tuple(sorted(s))


def bridges_and_tree(G, nodes):
    br = list(nx.bridges(G))
    H = G.copy()
    H.remove_edges_from(br)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph()
    T.add_nodes_from(set(part.values()))
    for u, v in br:
        T.add_edge(part[u], part[v], km=G[u][v]['km'])
    return br, part, T


def ilp_backbone(P, det_target):
    """Min-length two-edge-connected spanning subgraph on Delaunay + kNN candidates (HiGHS MILP, batched cuts)."""
    n = len(P)
    D0 = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    cand = set()
    for s in Delaunay(P).simplices:
        for i in range(3):
            a, b = sorted((int(s[i]), int(s[(i + 1) % 3])))
            if a != b:
                cand.add((a, b))
    for i in range(n):
        for j in np.argsort(D0[i], kind='stable')[1:13]:
            a, b = sorted((i, int(j)))
            cand.add((a, b))
    cand = sorted(cand)
    m = len(cand)
    c = np.array([D0[a, b] for a, b in cand])
    rows = []
    for v in range(n):
        r = np.zeros(m)
        for k, (a, b) in enumerate(cand):
            if a == v or b == v:
                r[k] = 1
        rows.append(r)

    def add_cut(S):
        r = np.zeros(m)
        for k, (a, b) in enumerate(cand):
            if (a in S) != (b in S):
                r[k] = 1
        rows.append(r)

    lo = np.array([2.0] * n + [2.0] * 0)
    for _ in range(60):
        A = np.array(rows)
        lbv = np.array([2.0] * A.shape[0])
        res = milp(c=c, integrality=np.ones(m), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(A, lbv, np.full(A.shape[0], np.inf)),
                   options={'presolve': True})
        if res.x is None:
            break
        sel = [cand[k] for k in range(m) if res.x[k] > 0.5]
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(sel)
        comps = list(nx.connected_components(G))
        if len(comps) > 1:
            for cc in comps[:-1]:
                add_cut(set(cc))
            continue
        br = list(nx.bridges(G))
        if not br:
            return sel, G
        for (u, v) in br[:15]:
            H = G.copy(); H.remove_edge(u, v)
            add_cut(set(nx.node_connected_component(H, u)))
    return None, None


def build_backbone_greedy(P, det_target):
    n = len(P)
    D0 = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    S_ = D0[iu]
    edges = set()
    for a, b in zip(*minimum_spanning_tree(D0).nonzero()):
        a, b = int(a), int(b)
        edges.add((min(a, b), max(a, b)))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a, b in edges:
        G.add_edge(a, b, km=float(D0[a, b]))

    # (a) cover bridges: best bridge-km per chord-km
    while True:
        br, part, T = bridges_and_tree(G, n)
        if not br:
            break
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in edges or part[i] == part[j]:
                    continue
                p = nx.shortest_path(T, part[i], part[j])
                gsum = sum(T[p[k]][p[k + 1]]['km'] for k in range(len(p) - 1))
                sc = gsum / max(float(D0[i, j]), 1e-9)
                if best is None or sc > best[0] + 1e-12:
                    best = (sc, i, j)
        if best is None:
            break
        _, i, j = best
        edges.add((i, j))
        G.add_edge(i, j, km=float(D0[i, j]))

    # (b) detour chords
    def dists():
        Dg = np.zeros((n, n))
        for i in range(n):
            d = nx.single_source_dijkstra_path_length(G, i, weight='km')
            for j in range(n):
                Dg[i, j] = d.get(j, 1e9)
        return Dg

    Dg = dists()
    det = float(np.mean(Dg[iu] / S_))
    while det > det_target:
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in edges:
                    continue
                w = float(D0[i, j])
                nd = np.minimum(Dg, np.minimum(Dg[:, [i]] + w + Dg[[j], :], Dg[:, [j]] + w + Dg[[i], :]))
                det2 = float(np.mean(nd[iu] / S_))
                if det2 < det - 1e-3:
                    sc = (det - det2) / max(w, 1e-9)
                    if best is None or sc > best[0] + 1e-12:
                        best = (sc, i, j)
        if best is None:
            break
        _, i, j = best
        edges.add((i, j))
        G.add_edge(i, j, km=float(D0[i, j]))
        Dg = dists()
        det = float(np.mean(Dg[iu] / S_))

    # (c) drop backbone edges that are not needed
    def ok(es):
        H = nx.Graph()
        H.add_nodes_from(range(n))
        for a, b in es:
            H.add_edge(a, b, km=float(D0[a, b]))
        if not nx.is_connected(H) or H.number_of_edges() != len(es):
            return False
        if list(nx.bridges(H)):
            return False
        Dd = np.zeros((n, n))
        for i in range(n):
            d = nx.single_source_dijkstra_path_length(H, i, weight='km')
            for j in range(n):
                Dd[i, j] = d.get(j, 1e9)
        return float(np.mean(Dd[iu] / S_)) < det_target

    changed = True
    while changed:
        changed = False
        for e in sorted(edges, key=lambda e: (-D0[e[0], e[1]], e[0], e[1])):
            trial = edges - {e}
            if ok(trial):
                edges = trial
                changed = True
    return sorted(edges)


def build_backbone(P, det_target):
    """ILP initial 2EC subgraph, then detour chords and dropping unneeded edges."""
    n = len(P)
    D0 = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    S_ = D0[iu]
    sel, _G = ilp_backbone(P, det_target)
    if sel is None:
        return build_backbone_greedy(P, det_target)
    edges = set(sel)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a, b in edges:
        G.add_edge(a, b, km=float(D0[a, b]))
    # (b) detour chords
    def dists():
        Dg = np.zeros((n, n))
        for i in range(n):
            d = nx.single_source_dijkstra_path_length(G, i, weight='km')
            for j in range(n):
                Dg[i, j] = d.get(j, 1e9)
        return Dg

    Dg = dists()
    det = float(np.mean(Dg[iu] / S_))
    while det > det_target:
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in edges:
                    continue
                w = float(D0[i, j])
                nd = np.minimum(Dg, np.minimum(Dg[:, [i]] + w + Dg[[j], :], Dg[:, [j]] + w + Dg[[i], :]))
                det2 = float(np.mean(nd[iu] / S_))
                if det2 < det - 1e-3:
                    sc = (det - det2) / max(w, 1e-9)
                    if best is None or sc > best[0] + 1e-12:
                        best = (sc, i, j)
        if best is None:
            break
        _, i, j = best
        edges.add((i, j))
        G.add_edge(i, j, km=float(D0[i, j]))
        Dg = dists()
        det = float(np.mean(Dg[iu] / S_))

    # (c) drop backbone edges that are not needed
    def ok(es):
        H = nx.Graph()
        H.add_nodes_from(range(n))
        for a, b in es:
            H.add_edge(a, b, km=float(D0[a, b]))
        if not nx.is_connected(H) or H.number_of_edges() != len(es):
            return False
        if list(nx.bridges(H)):
            return False
        Dd = np.zeros((n, n))
        for i in range(n):
            d = nx.single_source_dijkstra_path_length(H, i, weight='km')
            for j in range(n):
                Dd[i, j] = d.get(j, 1e9)
        return float(np.mean(Dd[iu] / S_)) < det_target

    changed = True
    while changed:
        changed = False
        for e in sorted(edges, key=lambda e: (-D0[e[0], e[1]], e[0], e[1])):
            trial = edges - {e}
            if ok(trial):
                edges = trial
                changed = True
    return sorted(edges)


def main(argv):
    city = json.load(open(argv[1]))
    P = np.asarray(city['peaks'], float)
    X = np.asarray(city['people'], float)
    npk = len(P)
    w = X[:, 2]
    tot = float(w.sum())
    Y = np.vstack([P, X[:, :2]])
    ctree = cKDTree(X[:, :2])

    bb = build_backbone(P, DET_TARGET)
    links = list(bb)
    idx_y = set(i for e in bb for i in e) & set(range(npk)) | {i for e in bb for i in e}
    used_cells = set()

    # coverage counts for the backbone
    cnt = np.zeros(len(X), int)
    for a, b in bb:
        cv = seg_cells(ctree, P[a], P[b])
        cnt[np.array(cv, int)] += 1
    covered = float(w[cnt > 0].sum())

    # free greedy coverage
    pairs = ctree.query_pairs(RADIUS, output_type='ndarray')
    covs = []
    lens = np.zeros(len(pairs))
    for t, (a, b) in enumerate(pairs):
        covs.append(seg_cells(ctree, X[a, :2], X[b, :2]))
        lens[t] = float(np.linalg.norm(X[a, :2] - X[b, :2]))
    gains = np.array([float(w[np.array(s, int)][cnt[np.array(s, int)] == 0].sum()) if s else 0.0 for s in covs])
    alive = np.ones(len(pairs), bool)
    chosen = []
    while covered / tot < PN_TARGET:
        ratio = np.where(alive, gains / np.maximum(lens, 1e-9), -1.0)
        k = int(np.argmax(ratio))
        if ratio[k] <= 0:
            break
        idx = np.array(covs[k], int)
        newm = cnt[idx] == 0
        if not newm.any():
            alive[k] = False
            continue
        chosen.append((int(pairs[k][0]) + npk, int(pairs[k][1]) + npk))
        cnt[idx[newm]] += 1
        covered += float(w[idx[newm]].sum())
        alive[k] = False
        newcells = set(idx[newm].tolist())
        for j in range(len(covs)):
            if alive[j] and newcells.intersection(covs[j]):
                ij = np.array(covs[j], int)
                gains[j] = float(w[ij][cnt[ij] == 0].sum())
                if gains[j] <= 0:
                    alive[j] = False
    # nodes: peaks then the cells the coverage used
    for e in chosen:
        used_cells.update(e)
    used_cells.update(i for e in bb for i in e if i >= npk)
    cells_sorted = sorted(used_cells)
    remap = {i: i for i in range(npk)}
    for t, c in enumerate(cells_sorted):
        remap[c] = npk + t
    nodes = [P[i].tolist() for i in range(npk)] + [Y[c].tolist() for c in cells_sorted]
    links = [(remap[a], remap[b]) for a, b in bb] + [(remap[a], remap[b]) for a, b in chosen]

    # join every piece to the backbone by its cheapest link
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for a, b in links:
        G.add_edge(a, b, km=float(math.dist(nodes[a], nodes[b])))
    comps = list(nx.connected_components(G))
    main_c = next(c for c in comps if 0 in c)
    rest = [c for c in comps if c is not main_c]
    while rest:
        mt = cKDTree(np.array([nodes[u] for u in sorted(main_c)]))
        best = None
        for ci, c in enumerate(rest):
            cl = sorted(c)
            d, j = mt.query(np.array([nodes[u] for u in cl]))
            k = int(np.argmin(d))
            if best is None or float(d[k]) < best[0] - 1e-12:
                best = (float(d[k]), ci, cl[k], sorted(main_c)[int(j[k])])
        dd, ci, u, v = best
        links.append((u, v))
        G.add_edge(u, v, km=dd)
        main_c |= rest[ci]
        rest = [c for i, c in enumerate(rest) if i != ci]

    # drop loose leaves while the people-near target holds
    nodes_xy = np.array(nodes)
    cnt = np.zeros(len(X), int)
    cl = {}
    for e in links:
        cv = seg_cells(ctree, nodes_xy[e[0]], nodes_xy[e[1]])
        cl[e] = cv
        cnt[np.array(cv, int)] += 1
    pop = float(w[cnt > 0].sum())
    tgt = PN_TARGET * tot
    deg = {}
    for a, b in links:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    bbset = set(bb)
    for e in list(links):
        if e in bbset:
            continue
        a, b = e
        if deg.get(a, 0) <= 1 or deg.get(b, 0) <= 1:
            idx = np.array(cl[e], int)
            loss = float(w[idx][cnt[idx] == 1].sum())
            if pop - loss >= tgt:
                links.remove(e)
                deg[a] -= 1
                deg[b] -= 1
                cnt[idx] -= 1
                pop -= loss

    # keep only the scored component, renumber
    G = nx.Graph()
    for i in range(len(nodes)):
        G.add_node(i)
    for a, b in links:
        if G.has_edge(a, b):
            continue
        G.add_edge(a, b, km=float(math.dist(nodes[a], nodes[b])))
    keep = sorted(nx.node_connected_component(G, 0))
    rn = {u: i for i, u in enumerate(keep)}
    out = {"nodes": [nodes[u] for u in keep],
           "links": [[rn[a], rn[b]] for a, b in links if a in rn and b in rn],
           "peaks": [rn[i] for i in range(npk)]}
    json.dump(out, open(argv[2], 'w'))


if __name__ == '__main__':
    main(sys.argv)
