"""Mask -> simplified outline polygons (pure numpy, runs inside Blender's Python)."""
import numpy as np, bpy

def contours(path, thr=0.5):
    img = bpy.data.images.load(path, check_existing=True); img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    a = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(a)
    m = a.reshape(h, w, 4)[..., 0] > thr
    m = np.pad(m, 1)
    return [p - 1 for p in _trace(m)], w, h

def _trace(m):
    # marching squares edge chaining on a binary grid (pixel-corner outlines)
    H, W = m.shape
    from collections import defaultdict
    nxt = defaultdict(list)
    d = m[1:, :] != m[:-1, :]
    for y, x in zip(*np.nonzero(d)):
        a, b = ((x, y + 1), (x + 1, y + 1)) if m[y, x] else ((x + 1, y + 1), (x, y + 1))
        nxt[a].append(b)
    d = m[:, 1:] != m[:, :-1]
    for y, x in zip(*np.nonzero(d)):
        a, b = ((x + 1, y + 1), (x + 1, y)) if m[y, x] else ((x + 1, y), (x + 1, y + 1))
        nxt[a].append(b)
    nxt = dict(nxt)
    polys = []
    while nxt:
        s = next(iter(nxt)); loop = [s]; cur = s
        while True:
            lst = nxt.get(cur)
            if not lst: break
            n = lst.pop()
            if not lst: del nxt[cur]
            if n == s: break
            loop.append(n); cur = n
        if len(loop) > 8:
            p = _simplify(np.array(loop, float), 1.2)
            if len(p) >= 3 and abs(_area(p)) > 40: polys.append(p)
    return polys

def _area(p):
    x, y = p[:, 0], p[:, 1]; return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))

def _simplify(p, tol):
    # smooth staircase then Douglas-Peucker
    k = 3; n = len(p)
    q = np.array([p[(np.arange(i - k, i + k + 1)) % n].mean(0) for i in range(n)])
    keep = np.zeros(n, bool); keep[0] = keep[n // 2] = True
    stack = [(0, n // 2), (n // 2, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1: continue
        a, b = q[i], q[j]; seg = b - a; L = np.hypot(*seg) or 1
        dd = np.abs(np.cross(seg, q[i + 1:j] - a)) / L
        t = np.argmax(dd)
        if dd[t] > tol:
            k2 = i + 1 + t; keep[k2] = True; stack += [(i, k2), (k2, j)]
    keep[n - 1] = True
    return q[keep]
