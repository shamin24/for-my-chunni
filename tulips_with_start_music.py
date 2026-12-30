# tulips.py by @ascthitics
# Fifteen tulips, brought up by the rain.
#
# Run it:  python3 tulips.py      (on Windows:  py tulips.py)
# It draws the whole thing, then opens it in your browser, every letter sharp.
# Add --terminal to play it as text right where you are.
#
# Free to read, run and learn from. Please don't repost the animation;
# credit @ascthitics if you share something you made with it.

# ------------------------------------------------------------ first run
# Gets numpy and scipy ready if this Python does not have them: they go into a folder of
# their own, .ascthitics in your home folder (delete it any time). Nothing else is changed.
def _setup(need):
    import importlib.util, os, subprocess, sys
    if all(importlib.util.find_spec(m) for m in need): return
    home = os.path.join(os.path.expanduser('~'), '.ascthitics', 'python%d.%d' % sys.version_info[:2])
    py = os.path.join(home, *(('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')))
    try:
        if os.path.realpath(sys.prefix) == os.path.realpath(home): raise OSError('still missing')
        if not os.path.exists(py) or subprocess.call([py, '-c', 'import ' + ', '.join(need)], stderr=subprocess.DEVNULL):
            print('First run: getting things ready. This takes a minute or two, once.', flush=True)
            subprocess.run([sys.executable, '-m', 'venv', home], check=True)
            subprocess.run([py, '-m', 'pip', 'install', '-q', '--disable-pip-version-check',
                            '--only-binary', ':all:', *need.values()], check=True)
        code = subprocess.call([py] + sys.argv)
    except KeyboardInterrupt:
        code = 1
    except (OSError, subprocess.CalledProcessError):
        code = 'That did not work. Check your internet connection and run it again, or install: ' + ' '.join(need.values())
    sys.exit(code)


_setup({'numpy': 'numpy', 'scipy': 'scipy'})


# ------------------------------------------------------------ toolkit
# The small helpers this scene uses.
import numpy as np
from scipy.ndimage import gaussian_filter

f32 = np.float32
TAU = 2 * np.pi
W, H, FPS = 1080, 1920, 30
ART_H = 1290
GLYPH_CELL = (11, 20)
DOT_CELL = (12, 12)

def cells(mode, cell=None, height=ART_H):
    cw, ch = cell or (GLYPH_CELL if mode == 'glyph' else DOT_CELL)
    return height // ch, W // cw               # rows, cols


def rgb(*v):
    return np.array(v, f32)


def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return smooth((t - a) / (b - a))


def ease_out(x):
    x = np.clip(x, 0, 1); return 1 - (1 - x) ** 3


def ease_back(x, s=1.7):
    x = np.clip(x, 0, 1); return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def pulse(t, t0, attack=.03, decay=.35):
    dt = np.asarray(t - t0, f32)
    tail = np.exp(-np.maximum(dt - attack, 0) / decay)
    return np.where(dt < 0, 0, np.where(dt < attack, dt / attack, tail))


def mix(a, b, k):
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    k = np.asarray(k, f32)
    ab = np.broadcast_shapes(a.shape, b.shape)
    # a per-pixel weight (R,C) against colours (...,3): give it a channel axis
    if k.ndim and ab[-1:] == (3,) and k.shape[-1:] != (1,) and k.shape != ab: k = k[..., None]
    return a + (b - a) * k


def hash2(x, y, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    h = (x.astype(np.int64) * 374761393 + y.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(f32) / f32(0xFFFFFF)


def noise(x, y, seed=0):
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = smooth(x - xi), smooth(y - yi)
    a, b = hash2(xi, yi, seed), hash2(xi + 1, yi, seed)
    c, d = hash2(xi, yi + 1, seed), hash2(xi + 1, yi + 1, seed)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


def fbm(x, y, octaves=4, seed=0):
    v, amp, tot = 0, 1.0, 0
    for o in range(octaves):
        v = v + noise(x, y, seed + o) * amp; tot += amp
        x, y, amp = x * 2.03 + 17.1, y * 2.03 + 9.3, amp * 0.5
    return v / tot


def rotate(P, yaw=0.0, pitch=0.0, roll=0.0):
    P = np.asarray(P, f32)
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], f32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], f32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], f32)
    return P @ (Rz @ Rx @ Ry).T


def _codes(ch, n):
    if isinstance(ch, str): code = ord(ch) if len(ch) == 1 else np.array([ord(x) for x in ch])
    elif isinstance(ch, list) or (isinstance(ch, np.ndarray) and ch.dtype.kind == 'U'):
        code = np.array([ord(x) if isinstance(x, str) else x for x in list(np.ravel(ch))])
    else: code = ch
    return np.broadcast_to(np.asarray(code), (n,))


class Grid:
    def __init__(self, mode='glyph', cell=None, height=ART_H):
        self.mode, self.height = mode, height
        self.cw, self.chh = cell or (GLYPH_CELL if mode == 'glyph' else DOT_CELL)
        self.aspect = self.chh / self.cw
        self.R, self.C = cells(mode, (self.cw, self.chh), height)
        self.r, self.c = np.mgrid[0:self.R, 0:self.C].astype(f32)
        self.ch = np.zeros((self.R, self.C), np.uint8)
        self.rgb = np.zeros((self.R, self.C, 3), f32)
        self.z = np.full((self.R, self.C), np.inf, f32)
        self.wash = np.zeros((self.R, self.C, 3), f32)   # soft colour field drawn under the glyphs
        self.block = np.zeros((self.R, self.C, 3), f32)  # opt-in: a solid colour filling the cell, glyph on top

    def tint(self, field, rgb):
        f = np.asarray(field, f32)
        self.wash += (f[..., None] if f.ndim == 2 else f) * np.asarray(rgb, f32)

    def splat(self, r, c, rgb, ch='*', thresh=.25):
        r, c = np.atleast_1d(np.asarray(r, f32)), np.atleast_1d(np.asarray(c, f32))
        n = len(r)
        rgb = np.broadcast_to(np.asarray(rgb, f32), (n, 3))
        code = _codes(ch, n)
        r0, c0 = np.floor(r), np.floor(c); fr, fc = r - r0, c - c0
        for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
            rr, cc = (r0 + dr).astype(int), (c0 + dc).astype(int)
            ok = (rr >= 0) & (rr < self.R) & (cc >= 0) & (cc < self.C) & (w > .02)
            if not ok.any(): continue
            np.add.at(self.rgb, (rr[ok], cc[ok]), rgb[ok] * w[ok, None])
            big = ok & (w >= thresh) & (rgb.max(-1) > 0)
            self.ch[rr[big], cc[big]] = code[big]

    def project(self, P, scale=20.0, dist=6.0, center=None):
        P = np.asarray(P, f32)
        cr, cc = center if center is not None else (self.R / 2, self.C / 2)
        depth = dist - P[:, 2]
        k = dist / np.maximum(depth, 1e-3)
        return cr - P[:, 1] * k * scale / self.aspect, cc + P[:, 0] * k * scale, depth


# ------------------------------------------------------------ bouquet kit
# What every bouquet shares: the canvas, the paper, the bow, the stems.
CELL = (5, 9)
GOLD = np.pi * (3 - 5 ** .5)
BLACK = (.004, .005, .008)
LUMA = np.array([.3, .59, .11], f32)
CHALK = np.array([1.0, .985, .95], f32)
SOFT = dict(letter=.68, dark=.76, soft=.45, hollow=.3, grain=.07, gap=.34, edge=.08, shadow=.36,
            cast=.34, depth=.34)

def blur_in(a, m, s):
    m = m.astype(f32)
    w = np.maximum(gaussian_filter(m, (s, s * 1.8)), 1e-4)
    if a.ndim == 3:
        return gaussian_filter(a * m[..., None], (s, s * 1.8, 0)) / w[..., None]
    return gaussian_filter(a * m, (s, s * 1.8)) / w


def unit(v):
    v = np.asarray(v, f32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def basis(d):
    d = unit(d)
    v = unit(np.cross([1, 0, 0], d))
    return np.cross(d, v), d, v


def place(P, at, d=(0, 1, 0), size=1.0, roll=0.0):
    P = np.asarray(P, f32)
    u, d, v = basis(d)
    c, s = np.cos(roll), np.sin(roll)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    x, z = x * c - z * s, x * s + z * c
    return np.asarray(at, f32) + size * (x[..., None] * u + y[..., None] * d + z[..., None] * v)


def fan(n, spread=.62, turn=0.0):
    i = np.arange(n)
    phi, a = spread * np.sqrt((i + .5) / n), i * GOLD + turn
    return np.stack([np.sin(phi) * np.sin(a), np.cos(phi), np.sin(phi) * np.cos(a)], -1).astype(f32)


def patch(ns, nw):
    return np.linspace(0, 1, ns, dtype=f32)[:, None], np.linspace(-1, 1, nw, dtype=f32)[None, :]


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1).astype(f32)


class Canvas:
    def __init__(self, g, spin=0.0, tilt=.42, scale=50.0, dist=16.0, center=None, look=(0, 1.15, 0),
                 light=(-.5, .68, .54), roll=0.0):
        self.g, self.spin, self.tilt, self.scale, self.dist = g, spin, tilt, scale, dist
        self.roll = roll                                 # leans the whole bunch in the picture plane
        self.center = center if center is not None else (g.R * .47, g.C / 2)
        self.look = np.asarray(look, f32)
        self.light = unit(light)
        self.half = unit(self.light + [0, 0, 1])
        self.z = np.full((g.R, g.C), np.inf, f32)
        self.id = np.full((g.R, g.C), -1, np.int32)
        self.word = np.zeros((g.R, g.C), np.int16)
        self.col = np.zeros((g.R, g.C, 3), f32)
        self.glow = np.zeros((g.R, g.C), f32)            # 1 = shines by itself: no shadow falls on it

    def rot(self, V):
        V = np.asarray(V, f32)
        return rotate(V.reshape(-1, 3), self.spin, self.tilt, self.roll).reshape(V.shape)

    def view(self, P):
        return self.rot(np.asarray(P, f32) - self.look)

    def cell(self, P):
        r, c, _ = self.g.project(self.view(np.asarray(P, f32).reshape(-1, 3)), self.scale, self.dist, self.center)
        return (r[0], c[0]) if len(r) == 1 else (r, c)

    def put(self, Q, col, part, word, glow=0.0):
        g = self.g
        Q = Q.reshape(-1, 3)
        r, c, d = g.project(Q, self.scale, self.dist, self.center)
        fin = np.isfinite(r) & np.isfinite(c) & np.isfinite(d)
        ri, ci = np.round(np.where(fin, r, -9)).astype(int), np.round(np.where(fin, c, -9)).astype(int)
        ok = fin & (ri >= 0) & (ri < g.R) & (ci >= 0) & (ci < g.C) & (d > 0)
        ok[ok] &= d[ok] < self.z[ri[ok], ci[ok]]
        o = np.flatnonzero(ok)
        if not len(o): return
        o = o[np.argsort(-d[o])]                          # far first, so the nearest is written last
        ri, ci = ri[o], ci[o]
        self.z[ri, ci] = d[o]
        col = np.asarray(col, f32)
        self.col[ri, ci] = col.reshape(-1, 3)[o] if col.ndim > 1 else col
        self.id[ri, ci] = np.broadcast_to(part, Q.shape[:1])[o] if np.ndim(part) else part
        self.word[ri, ci] = word
        self.glow[ri, ci] = np.broadcast_to(glow, Q.shape[:1])[o] if np.ndim(glow) else glow

    def paint(self, P, col, part, word=0, amb=.36, back=.5, spec=0.0, gloss=18.0, rim=0.0, glow=0.0):
        Q = self.view(P)
        n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        n *= np.where(n[..., 2:3] < 0, -1, 1)             # face the camera
        d = (n * self.light).sum(-1)
        lum = amb + (1 - amb) * (np.clip(d, 0, 1) + back * np.clip(-d, 0, 1))
        col = np.asarray(col, f32) * lum[..., None]
        if spec: col = col + spec * np.clip((n * self.half).sum(-1), 0, 1)[..., None] ** gloss
        if rim: col = col + rim * ((1 - n[..., 2]) ** 3)[..., None]
        part = np.broadcast_to(part, Q.shape[:2]).reshape(-1) if np.ndim(part) else part
        self.put(Q, col, part, word, glow)

    def tube(self, line, rad, col, part, word=0, sides=7, **kw):
        line = np.asarray(line, f32)
        t = unit(np.gradient(line, axis=0))
        u = unit(np.cross(t, [0, 0, 1.0]) + [1e-4, 0, 0])
        v = np.cross(t, u)
        a = np.linspace(0, TAU, sides, endpoint=False, dtype=f32)[None, :, None]
        rad = np.broadcast_to(np.asarray(rad, f32), line.shape[:1])[:, None, None]
        P = line[:, None] + rad * (np.cos(a) * u[:, None] + np.sin(a) * v[:, None])
        if np.ndim(col) == 2: col = np.asarray(col, f32)[:, None]
        self.paint(P, col, part, word, **kw)

    def dots(self, P, col, part, word=0, glow=1.0):
        self.put(self.view(np.asarray(P, f32).reshape(-1, 3)), col, part, word, glow)

    def close_holes(self):
        for ax, pin in ((1, True), (0, True), (1, False), (0, False)):   # twice: a 1 x 2 gap needs it
            a, b = np.roll(self.id, 1, ax), np.roll(self.id, -1, ax)
            za, zb = np.roll(self.z, 1, ax), np.roll(self.z, -1, ax)
            hole = (self.id < 0) & (a >= 0) & (b >= 0)
            if pin:
                hole |= (a == b) & (a >= 0) & (a != self.id) & (za < self.z - .05) & (zb < self.z - .05)
            if not hole.any(): continue
            for sh, m in ((1, hole & (za <= zb)), (-1, hole & (za > zb))):
                for buf in (self.z, self.id, self.word, self.col, self.glow):
                    buf[m] = np.roll(buf, sh, ax)[m]

    def ink(self, g, words, shadow=.42, gap=.5, edge=.22, lift=1.45, show=None, cast=.3, depth=.28,
            letter=0.0, dark=1.0, soft=0.0, hollow=0.0, grain=0.0, mute=0.0):
        self.close_holes()
        on = self.id >= 0
        if show is not None: on &= np.asarray(show) > .5
        z = np.where(self.id >= 0, self.z, 1e3)
        k = np.ones(z.shape, f32)
        lx, ly = self.light[0], self.light[1]
        n = np.hypot(lx * 1.8, ly) + 1e-6
        for step, w in ((1, 1.0), (2, .7), (3, .45)):      # towards the light: up and to its side
            dr, dc = int(round(-ly / n * step * 1.15)), int(round(lx * 1.8 / n * step * 1.15))
            nz, nid = np.roll(z, (-dr, -dc), (0, 1)), np.roll(self.id, (-dr, -dc), (0, 1))
            k *= 1 - shadow * w * ((nid != self.id) & (nz < z - .04) & (nz > z - 1.4))
        grp = self.id // 100                               # a whole flower (ids 100 i + petal)
        for step, w in ((5, 1.0), (8, .6)):                # one flower's shadow on the next
            dr, dc = int(round(-ly / n * step * 1.15)), int(round(lx * 1.8 / n * step * 1.15))
            nz, ng = np.roll(z, (-dr, -dc), (0, 1)), np.roll(grp, (-dr, -dc), (0, 1))
            k *= 1 - cast * w * ((ng != grp) & (nz < z - .12) & (nz > z - 1.6))
        if depth and on.any():                             # the back of the bunch sits in its own shade
            z0, z1 = np.percentile(z[self.id >= 0], (3, 97))
            k *= 1 - depth * np.clip((z - z0) / max(z1 - z0, 1e-3), 0, 1) ** 1.3
        k = 1 - (1 - k) * (1 - self.glow)
        behind = np.zeros(z.shape, bool); front = np.zeros(z.shape, bool); lit = np.zeros(z.shape, bool)
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 2), (0, -2)):
            nz, nid = np.roll(z, (-dr, -dc), (0, 1)), np.roll(self.id, (-dr, -dc), (0, 1))
            other = nid != self.id
            behind |= other & (nz < z - .03)
            f = other & (nz > z + .03)
            front |= f
            lit |= f & ((dc * lx - dr * ly) > 0)
        k *= np.where(behind, 1 - gap * (1 - self.glow), 1)
        k *= np.where(front & ~behind, np.where(lit, 1 + edge, 1 - edge * .6), 1)
        have = self.id >= 0
        if hollow and have.any():                          # soft occlusion: what sits in a hollow is darker
            dz = z - blur_in(z, have, 2.4)
            k *= 1 - hollow * np.clip(dz / .3, -.45, 1) * (1 - self.glow)
        if soft and have.any():                            # shading spread over a few cells: no ink lines
            k = mix(blur_in(k, have, soft), k, self.glow)
            base = mix(blur_in(self.col, have, soft * .42), self.col, self.glow[..., None])
            col = base * k[..., None]
        else:
            col = self.col * k[..., None]
        if mute: col = col + ((col * LUMA).sum(-1, keepdims=True) - col) * mute
        ch = np.zeros(z.shape, np.uint8)
        for i, w in enumerate(words):                      # each part written in its own word
            m = on & (self.word == i)
            if not m.any(): continue
            codes = np.frombuffer(w.encode(), np.uint8)
            ch[m] = codes[((g.c + g.r * 3).astype(int) % len(codes))[m]]
        g.ch[on] = ch[on]
        if not (letter or grain or dark != 1.0):
            g.block[on] = col[on]
            g.rgb[on] = (col[on] * lift + .07) * (.88 + .24 * hash2(g.r, g.c, 7)[on])[:, None]
        else:
            blk = col * dark * (1 + grain * (2 * hash2(g.r, g.c, 11) - 1))[..., None]
            lum = np.clip((col * LUMA).sum(-1) * 1.35, 0, 1)
            w = letter * (.42 + .58 * lum ** .6)           # dark blocks keep a dimmer letter
            top = np.maximum(col + (CHALK - col) * w[..., None], col * lift)
            g.block[on] = blk[on]
            g.rgb[on] = (top[on] + .05) * (.9 + .2 * hash2(g.r, g.c, 7)[on])[:, None]
        self.on = on
        return int(on.sum())


def heads(n, spread=.5, length=2.95, dome=.14, bias=.6, turn=0.0, lean=.18):
    d = fan(n, spread, turn)
    d = rotate(d, 0, lean)
    k = np.arccos(np.clip(d[:, 1], -1, 1)) / max(spread, 1e-3)
    at = d * (length * (1 - dome * k ** 2))[:, None]
    face = unit(d + bias * np.array([0, .25, 1.0], f32))
    return at.astype(f32), face, d


def stem_line(at, d, n=150, below=.9, splay=.4):
    s = np.linspace(-below, 1, n, dtype=f32)[:, None]
    up = np.clip(s, 0, 1)
    side = np.array([d[0], 0, d[2]], f32)
    k = up ** .7                                         # gathered at the tie, fanning out higher up
    line = at * up * np.concatenate([k, np.ones_like(k), k], 1)
    under = np.clip(-s, 0, 1)
    return line + under * np.array([-side[0] * splay, -1.0, -side[2] * splay], f32)


def wrap(cv, paper, lining, part, word, r0=.17, r1=1.95, height=2.3, dip=.45, rise=1.0, spread=1.0,
         turn=0.0, seed=0, skirt=.38, crease=.12, na=640, nh=120, corner=.2, corner_at=2.3,
         ruffle=0.0, waves=7, slope=.8, bell=.2, lean=0.0):
    if rise <= .02 or spread <= .02: return
    h = np.linspace(-skirt / height, 1, nh, dtype=f32)[:, None]
    a = np.linspace(-np.pi, np.pi, na, dtype=f32)[None, :]
    a = a[:, np.abs(a[0]) >= np.pi * (1 - spread) - 1e-3]
    if a.shape[1] < 3: return
    front = np.exp(-(a / 1.25) ** 2)
    corners = np.exp(-((np.abs(a) - corner_at) / .42) ** 2)
    top = 1 - dip * front + corner * corners + .025 * np.sin(9 * a + seed)
    if ruffle: top = top + ruffle * np.sin(waves * a + 2 * seed) * (1 - .6 * front)
    if lean: top = top + lean * np.sin(a)
    hh = np.where(h > 0, h * top * rise, h * rise)
    flare = np.where(hh > 0, slope * np.abs(hh) + bell * np.abs(hh) ** 2.4, np.abs(hh) * .4)
    rad = r0 + (r1 - r0) * flare * (1 + .05 * np.cos(5 * a + seed) + .025 * np.cos(11 * a + 2 * seed))
    rad = rad * (1 + .02 * np.sin(23 * a) * (hh > .5))
    P = xyz(rad * np.sin(a + turn), hh * height, rad * np.cos(a + turn))
    out = cv.rot(xyz(np.sin(a + turn), 0 * a + .35, np.cos(a + turn)))[..., 2] > 0    # outside faces us
    n1 = fbm(a * 5 + seed, hh * 7 + 3, 3, seed)
    pleat = 1 - .3 * np.clip(1 - hh * 2.2, 0, 1) ** 2 * (.5 + .5 * np.cos(a * 13))
    tone = (1 + crease * 2 * (n1 - .5)) * pleat
    seam = 1 - .22 * np.exp(-((a - .55 + .5 * hh) / .05) ** 2) * (hh > 0)             # the sheet's own edge
    c_out = rgb(*paper) * (tone * seam * (.86 + .14 * np.clip(hh, 0, 1)))[..., None]
    c_in = rgb(*lining) * (tone * (.5 + .45 * np.clip(hh, 0, 1) ** 1.5))[..., None]
    edge = np.clip((h - .955) / .045, 0, 1) * (h > 0)                                 # a pale cut edge
    c_out = c_out * (1 + .28 * edge)[..., None]
    cv.paint(P, np.where(np.broadcast_to(out, P.shape[:2])[..., None], c_out, c_in), part, word,
             amb=.42, back=.35)


def bow(cv, col, part, word, at=(0, .08, .25), size=1.25, tie=1.0, face=(0, .3, 1), sway=0.0):
    if tie < 0: return
    c0 = rgb(*col)

    def out(P):                                           # bow space (x right, y up, z towards us)
        return place(np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1), at, face, size)
    a = np.linspace(0, TAU, 40, dtype=f32)[None, :]
    yb = np.linspace(-.055, .055, 5, dtype=f32)[:, None]
    cv.paint(xyz(.185 * np.sin(a), yb + .02, .185 * np.cos(a)), c0 * .82, part, word, spec=.3)
    if tie <= .02: return
    k = float(ease_back(tie, 1.4))
    s, w = patch(30, 15)
    for sx in (-1, 1):                                    # the loops: fat teardrops, puffed towards us
        half = .3 * np.clip(np.sin(np.pi * s ** .55), 0, 1) ** .7
        P = xyz(sx * (.04 + .5 * s), w * half + .22 * s - .1 * s ** 2 + .04 * sx * sway * s,
                .2 * np.sin(np.pi * s) * (1 - w ** 2) + .03)
        fold = 1 - .5 * np.exp(-(w / .28) ** 2) * (1 - s) ** 1.3
        sheen = .74 + .36 * np.exp(-((w - .4) / .45) ** 2)
        cv.paint(out(P * k), c0 * (fold * sheen)[..., None], part + 1 + (sx > 0),
                 word, spec=.45, gloss=10)
    for sx in (-1, 1):                                    # the tails hang, a little apart
        cut = 1 - .14 * (1 - np.abs(w))
        ss = s * cut * np.clip(tie * 1.2, 0, 1)
        P = xyz(sx * (.05 + .17 * ss + .04 * np.sin(5 * ss + sway * 2 + sx)) + w * .09 * (.55 + .45 * ss),
                -.92 * ss ** 1.05, .05 * np.sin(6 * ss + sway) + .05 + .12 * ss + 0 * w)
        tone = .68 + .32 * np.cos(7 * ss + sx) ** 2
        cv.paint(out(P), c0 * tone[..., None] * .9, part + 3 + (sx > 0), word,
                 spec=.35, gloss=10)
    th, ph = np.linspace(0, np.pi, 9, dtype=f32)[:, None], np.linspace(0, TAU, 14, dtype=f32)[None, :]
    P = xyz(.1 * np.sin(th) * np.cos(ph), .09 * np.cos(th), .08 * np.sin(th) * np.sin(ph) + .08)
    cv.paint(out(P * min(1, tie * 3)), c0 * 1.08, part + 5, word, spec=.5, gloss=8)


def haze(g, t, col, at, rad=(52, 78), k=1.0, word='air', seed=5, wash=.22, drift=1.0):
    if k <= .01: return
    d2 = ((g.r - at[0]) / rad[0]) ** 2 + ((g.c - at[1]) / rad[1]) ** 2
    smoke = fbm(g.c * .03 + t * .05 * drift, g.r * .055 - t * .035 * drift, 3, seed)
    f = np.exp(-2.4 * d2) * (.3 + .7 * smoke) * k
    free = (g.ch == 0) & (g.block.max(-1) <= 0)
    m = free & (f > .035)
    codes = np.frombuffer(word.encode(), np.uint8)
    g.ch[m] = codes[((g.c + g.r * 3).astype(int) % len(codes))[m]]
    g.rgb[m] = (rgb(*col) * (f * (.75 + .5 * hash2(g.r, g.c, seed)))[..., None])[m]
    if wash: g.tint(np.exp(-2.0 * d2) * k * wash * free, col)


def motes(g, t, n, col, box=(8, 120, 12, 204), seed=2, rise=.9, size=1.0):
    rnd = np.random.default_rng(seed)
    r0, r1, c0, c1 = box
    ph, sp = rnd.random(n), rnd.uniform(.5, 1.3, n)
    c = c0 + (c1 - c0) * rnd.random(n) + 3 * np.sin(t * .5 * sp + ph * 9)
    r = r1 - ((t * rise * sp + ph * (r1 - r0)) % (r1 - r0))
    lit = size * (.35 + .65 * np.sin(t * 1.1 * sp + ph * 20) ** 2) * np.clip((r1 - r) / 8, 0, 1) \
        * np.clip((r - r0) / 8, 0, 1)
    ri, ci = np.clip(np.round(r).astype(int), 0, g.R - 1), np.clip(np.round(c).astype(int), 0, g.C - 1)
    ok = g.block[ri, ci].max(-1) <= 0
    if ok.any():
        g.splat(r[ok], c[ok], rgb(*col) * lit[ok, None], np.where(ph[ok] > .7, ord('*'), ord('.')), .3)


def drift(cv, t, n, col, part, word, born=3.2, seed=9, box=(2.1, 4.6, 1.6), fall=.42, size=.05):
    rnd = np.random.default_rng(seed)
    x0, ph, sp = rnd.uniform(-1, 1, n), rnd.random(n), rnd.uniform(.7, 1.3, n)
    z0 = rnd.uniform(-1, 1, n)
    age = (t - born) * sp * fall / box[1] + ph
    live = (t - born) * sp * fall / box[1] + ph > 1          # only petals that entered from the top
    y = box[1] - (age % 1) * (box[1] + .9) - .3
    x = x0 * box[0] + .22 * np.sin(t * 1.3 * sp + ph * 9)
    z = z0 * box[2] + .2 * np.cos(t * 1.1 * sp + ph * 5)
    c = np.stack([x, y, z], -1).astype(f32)[live]
    if not len(c): return 0
    tw = (t * 2.2 * sp + ph * 6)[live]
    pts, cols = [], []
    for du, dv in ((-1, 0), (-.33, 0), (.33, 0), (-.33, 1), (.33, 1), (1, 1)):
        # a slanted little blob
        pts.append(c + size * np.stack([du * np.cos(tw), .8 * dv + .3 * du * np.sin(tw), du * np.sin(tw)], -1))
        cols.append(np.broadcast_to(rgb(*col), c.shape) * (.7 + .4 * np.cos(tw + du) ** 2)[:, None])
    cv.dots(np.vstack(pts), np.vstack(cols), part + np.tile(np.arange(len(c)), len(pts)), word, glow=.8)
    return len(c)


def footer(g, rows=13):
    k = np.clip((g.R - rows + 4 - g.r) / 5, .0, 1)[..., None]
    g.rgb *= k; g.block *= k


# ------------------------------------------------------------ the scene
# tulips.py: fifteen tulips, brought up by the rain.
# Drops fall on a black screen; where they land, shoots come
# up, are gathered into a slanting bunch with sprigs of white
# waxflower, and colour. A paper sleeve closes behind them,
# open down the front so the stems show. Later the sun breaks
# through: a faint rainbow stands behind the bunch and the
# tulips open wide, as real ones do, then close as it goes.
import numpy as np

TITLE, MODE, DURATION, BPM = 'tulips.py', 'glyph', 21.0, 66
LOOP = False                           # it ends in bloom
CODE_SCROLL = 3.3                      # this file, lines a second
ACCENT = (245, 130, 165)
WORDS = ['tulip', 'leaf', 'stem', 'paper', 'bow', 'wax']
TULIP, LEAF, STEM, PAPER, BOW, WAX = range(6)
N, DONE = 15, 3.0                      # tulips; all in bloom
SUN, NOON, DIM, GONE = 6.5, 8.0, 9.5, 11.2
AT, FACE, DIRS = heads(N, .46, 2.72, .17, .35, turn=.5)
rng = np.random.default_rng(9)
ROLL = rng.uniform(0, TAU, N)
ROW = np.argsort(np.argsort(AT[:, 0]))  # place in the row
FOOT = (ROW - (N - 1) / 2) * .24        # where each comes up
SLANT = -.27                           # the bunch leans right


# ------------------------------------------------------ rain
DROPS, SPEED = 170, 330
FALLS = np.sort(rng.uniform(.01, 2.25, DROPS))
WHERE = rng.uniform(14, 202, DROPS)
GROUND = rng.uniform(112, 121, DROPS)
WATER = rgb(.45, .68, .95)


def rain(g, t):
    # thin streaks come down fast; each ends in a splash
    for t0, c, end in zip(FALLS, WHERE, GROUND):
        r = (t - t0) * SPEED
        if r <= 0: continue
        k = np.arange(max(0, int(r) - 13), int(min(r, end)))
        wet(g, k, int(c), (k - r + 14) / 14)
        splash(g, (r - end) / SPEED / .28, end, c)


def splash(g, a, r, c):
    # a: how far through its short life the splash is
    if not 0 < a < 1: return
    x = np.array([-1, -.5, .5, 1]) * 7 * a
    y = 5 * a * (1 - a) * np.array([2, 4, 4, 2])
    wet(g, (r - y).astype(int), (c + x).astype(int), 1 - a)


def wet(g, r, c, k):
    # a cell of water: a blue block with a letter of "rain"
    k = (np.ones(np.shape(r)) * k)[:, None]
    g.block[r, c] = mix(g.block[r, c], WATER * .75, .8 * k)
    g.rgb[r, c] = WATER * (.3 + k)
    g.ch[r, c] = [ord('rain'[i % 4]) for i in r]


# --------------------------------------------------- growing
def up(i, t):
    # how much of stem i has come out of the ground
    t0 = .38 + .03 * (i * 4 % N)
    return ease_out(ramp(t, t0, t0 + .85))


def gather(t):
    # 0: fifteen shoots in a row, 1: one bunch, tied
    return ramp(t, 1.05, 1.85)


def stem(i, t):
    # the line of stem i, foot to head, as far as it is up
    s = np.linspace(0, 1, 130)[:, None]
    row = np.array([FOOT[i], -1, 0]) + s * [.06, 2.7, 0]
    line = mix(row, stem_line(AT[i], DIRS[i], 130), gather(t))
    return line[:max(3, int(130 * up(i, t)))]


# ---------------------------------------------------- paper
SKY, IVORY = (.80, .91, 1.0), (1.5, 1.38, 1.2)


def paper(cv, t):
    # a sleeve of pale blue paper, ivory inside. It rises
    # behind the stems and stops short of closing in front
    rise = ease_out(ramp(t, 1.2, 1.95))
    shut = .3 + .49 * ramp(t, 1.35, 2.2)
    wrap(cv, SKY, IVORY, 4000, PAPER, r0=.2, r1=1.6,
         height=2.3, dip=.3, rise=rise, spread=shut,
         corner=.1, corner_at=2.0, slope=.85, bell=.12,
         lean=-.07, skirt=.3)


def ribbon(cv, t):
    # a thin rose-coloured ribbon is tied last
    tie = ramp(t, 2.4, 3.0) if t > 2.1 else -1
    bow(cv, (.80, .42, .48), 4100, BOW, size=.8, tie=tie,
        at=(0, .06, .22), sway=np.sin(t * 1.3))


# -------------------------------------------------- a tulip
PINK = rgb(.50, .10, .22), rgb(.95, .52, .62)
YELLOW = rgb(.58, .34, .06), rgb(.96, .80, .34)
CREAM = rgb(.62, .55, .32), rgb(1.0, .95, .80)
VIOLET = rgb(.24, .13, .34), rgb(.70, .55, .80)
CORAL = rgb(.52, .12, .07), rgb(.95, .46, .32)
MIXED = [PINK, YELLOW, CREAM, VIOLET, CORAL]
COLORS = [MIXED[int(k)] for k in '213400311440232']
GREEN = rgb(.16, .34, .12), rgb(.46, .66, .30)


def petal(j, o):
    # petal j of a tulip that is o open: 0 an egg, 1 a
    # goblet, 2 flung wide. We walk up it from the base,
    # out along the bottom of the cup and then up its wall
    s, w = patch(34, 32)
    inner = j % 2
    wall = np.interp(o, [0, 1, 2], [-.62, .02, .52])
    lean = 1.5 * np.clip(1 - s / .42, 0, 1) + wall * s ** .8
    lean = lean + .5 * min(o, 1) * np.clip(s - .75, 0, 1)
    out = np.cumsum(np.sin(lean), 0) / 34 * (1 - .17 * inner)
    y = np.cumsum(np.cos(lean), 0) / 34 * 1.12
    half = .37 * np.clip(np.sin(np.pi * s ** .72), 0, 1) ** .75
    turn = w * np.minimum(half / np.maximum(out, .05), 1.04)
    rad = out + .04 * w ** 2 * (1 - inner)
    a = j * TAU / 6 + turn
    return xyz(rad * np.sin(a), y, rad * np.cos(a)), s, w


def paint_petal(s, w, base, lip):
    # dark at the base, light at the lip, a faint ridge
    col = mix(base, lip, smooth(s * 1.1 - .05)[..., None])
    ridge = np.exp(-(w / .1) ** 2) * (1 - s) * .22
    edge = .22 * np.abs(w) ** 5 * s
    return col * (1 - ridge + edge)[..., None]


def opened(i, t):
    # goblets by three seconds; in the sun they go wide
    t0 = 2.0 + .025 * i
    return (ramp(t, t0, t0 + .62)
            + .7 * warmth(t - .3 - .03 * i))


def tulip(cv, i, t):
    # a green bud swells on its stem, colours, and opens
    line = stem(i, t)
    if up(i, t) <= .02: return
    ripe = ramp(t, 1.4 + .025 * i, 2.1 + .025 * i)
    cv.tube(line, .035, rgb(.30, .55, .24), 2000 + i, STEM)
    size = mix(.26 * up(i, t), .76, ripe)
    face = unit(mix([0, 1, 0], FACE[i], gather(t))
                + warmth(t) * np.array([-.18, 0, .12]))
    base, lip = (mix(a, b, ripe) for a, b in
                 zip(GREEN, COLORS[i]))
    for j in range(6):
        P, s, w = petal(j, opened(i, t))
        cv.paint(place(P, line[-1], face, size, ROLL[i]),
                 paint_petal(s, w, base, lip), 100 * i + j,
                 TULIP, amb=.42, back=.5, spec=.1)
    if opened(i, t) > 1.04:
        heart(cv, i, line[-1], face, size)


def heart(cv, i, at, face, size):
    # seen only when it is wide open: a pale pistil and six
    # dark stamens round it
    rod = np.linspace([0, .04, 0], [0, .34, 0], 20)
    cv.tube(place(rod, at, face, size), .05,
            rgb(.80, .86, .45), 100 * i + 8, TULIP)
    for a in np.arange(6) * TAU / 6:
        tip = [.17 * np.sin(a), .33, .17 * np.cos(a)]
        rod = np.linspace([0, .06, 0], tip, 24)
        cv.tube(place(rod, at, face, size), .026,
                rgb(.20, .10, .16), 100 * i + 9, TULIP)


# --------------------------------------------------- leaves
def strap(cv, at, d, long, curl, part, k):
    # a tulip leaf: long, broad, a little wavy, arching over
    s, w = patch(90, 22)
    half = .20 * np.clip(np.sin(np.pi * s ** .6), 0, 1) ** .7
    bend = curl * s ** 2
    y = long * s * np.cos(bend * .7)
    z = (long * s * np.sin(bend * .7) - .35 * half * w ** 2
         + .035 * np.sin(9 * s + part) * w)
    line = .1 * np.cos(w * 14) - .18 * np.exp(-(w / .12) ** 2)
    col = rgb(.36, .54, .36) * (.6 + .5 * s + line)[..., None]
    side = np.arctan2(-d[0], d[2])
    cv.paint(place(xyz(w * half, y, z), at, d, k, side), col,
             part, LEAF, back=.6, spec=.12)


RIM = [  # which way, how long, how far it curls over
    ((-.56, 1.6, -.1), 2.0, .12), ((-.40, 1.6, .3), 1.5, .1),
    ((.62, 1.6, .05), 1.85, .3), ((.62, 1.5, .55), 1.3, .9),
    ((-.20, 1.4, .72), 1.1, 1.0), ((.1, 1.6, -.45), 1.8, .2)]


def leaves(cv, t):
    # they come up with the stems, then arch out between
    # the heads and over the edge of the paper
    for i, (d, long, curl) in enumerate(RIM):
        k = ease_back(ramp(t, 1.5 + .05 * i, 2.4 + .05 * i), 1)
        d = unit(d)
        if k > .02:
            strap(cv, d * 1.1, d, long, curl, 3000 + i, k)


# ------------------------------------------------ waxflower
def gaps(n):
    # the n widest gaps between the tulips, widest first
    at, face, d = heads(160, .54, 2.95, .2, .3)
    room, best = np.min(np.linalg.norm(
        at[:, None] - AT - FACE * .3, axis=-1), 1), []
    for _ in range(n):
        best.append(int(room.argmax()))
        away = np.linalg.norm(at - at[best[-1]], axis=-1)
        room = np.minimum(room, away * .8)
    return at[best], face[best], d[best]


SPRIGS = gaps(10)


def blossom(cv, at, face, size, part):
    # five round white petals and a small pink eye
    s, w = patch(7, 30)
    a = w * np.pi
    r = s * (.72 + .28 * np.abs(np.cos(2.5 * a)))
    P = xyz(r * np.sin(a), .25 * r ** 2, r * np.cos(a))
    col = mix(rgb(.72, .34, .42), rgb(.98, .94, .90),
              smooth((s - .15) / .3)[..., None])
    cv.paint(place(P, at, face, size), col + 0 * P, part, WAX,
             amb=.6, back=.6)


def waxflower(cv, t):
    # sprigs of it push up through the gaps between tulips
    for i, (at, face, d) in enumerate(zip(*SPRIGS)):
        k = ease_out(ramp(t, 1.7 + .06 * i, 2.5 + .05 * i))
        if k < .03: continue
        root = d * 1.6
        for j, off in enumerate(fan(8, 1.3, i)):
            tip = root + (at + off * [.24, .2, .24] - root) * k
            twig = np.linspace(root, tip, 60)
            cv.dots(twig, rgb(.30, .42, .26), 5000 + 100 * i,
                    STEM, glow=.2)
            blossom(cv, tip, unit(face + off), .085 * k,
                    5001 + 100 * i + j)


# ------------------------------------------------------ sun
def warmth(t):
    # 0 grey day, 1 full sun
    return ramp(t, SUN, NOON) - ramp(t, DIM, GONE)


def turn_light(cv, t):
    # the light swings round to the upper left, and lower
    k = warmth(t)
    cv.light = unit(mix([-.5, .68, .54], [-.85, .5, .45], k))
    cv.half = unit(cv.light + [0, 0, 1])


def sunshine(g, t):
    # warm light sweeps across from the upper left corner
    far = (g.c + g.r * 1.8) / (g.C + g.R * 1.8)
    k = smooth((ramp(t, SUN, NOON) * 1.5 - far) / .4)
    k = (k * (1 - ramp(t, DIM, GONE)))[..., None]
    warm = mix(1, rgb(1.22, 1.10, .90), k)
    g.block *= warm
    g.rgb *= warm


BOW7 = np.array([
    [.60, .16, .16], [.62, .34, .14], [.58, .52, .18],
    [.20, .48, .24], [.16, .40, .56], [.20, .24, .56],
    [.38, .20, .50]])                  # red outside


def rainbow(g, t):
    # a faint arc behind the bunch: soft bands with letters,
    # only in the cells where nothing else is drawn
    y, x = (g.r - 63) * 1.8, g.c - g.C / 2
    band = (98 - np.hypot(x, y)) / 17
    k = np.clip(np.sin(np.pi * np.clip(band, 0, 1)), 0, 1)
    k = k * smooth((30 - y) / 70) * warmth(t - .4)
    m = (k > .03) & (g.ch == 0) & (g.block.max(-1) <= 0)
    i = np.clip(band[m] * 6, 0, 5.99)
    j, f = i.astype(int), (i % 1)[:, None]
    col = mix(BOW7[j], BOW7[j + 1], f) * k[m][:, None]
    g.block[m] = col * .30
    g.rgb[m] = col * .66
    g.ch[m] = [ord('rainbow'[int(c) % 7]) for c in g.c[m]]


def glow(g, t):
    # the air: cool and dim after rain, golden in the sun
    k, w = ramp(t, 1.6, 3.2), warmth(t)
    col = mix(rgb(.26, .40, .56), rgb(.95, .62, .24), w)
    haze(g, t, col, (52, 116), (54, 88), k * (.6 + .4 * w),
         'sun' if w > .5 else 'air', wash=.2)
    motes(g, t, 40, (1.3, 1.1, .7), size=w)


# ------------------------------------------------------ air
def spin(t):
    # a slow turn in the hand, first one way then the other
    return .27 * np.sin(TAU * (t - 1.2) / 11.5)


def petals(cv, t):
    # a few loose petals come down
    return drift(cv, t, 14, (.90, .50, .60), 6000, TULIP)


BEADS = AT + FACE * .5 + rng.normal(0, .13, (N, 3))


def dew(g, cv, t):
    # drops left by the rain catch the light: all together
    # when it stops, then in turn, and brightest in the sun
    if t < DONE - .1: return
    for i, bead in enumerate(BEADS):
        first = pulse(t, DONE - .06 + .03 * i, .06, .3)
        turn = np.sin(t * 1.7 + i * 2.4) ** 12
        k = max(first, turn * (.55 + .45 * warmth(t)))
        if k > .05: gleam(g, *cv.cell(bead), k)


def gleam(g, r, c, k):
    # a four-pointed star of light laid over the blocks
    y, x = np.abs(g.r - round(r)) * 1.8, np.abs(g.c - round(c))
    star = np.clip(1.15 - (x + y) / (9 * k), 0, 1)
    star = star * (np.minimum(x, y) < 1) * k
    light = star[..., None] * rgb(1.0, .97, .88)
    g.block += light
    g.rgb += light


def frame(t):
    g = Grid(MODE, CELL)
    cv = Canvas(g, spin(t), scale=45, center=(71, g.C / 2),
                roll=SLANT * gather(t))
    turn_light(cv, t)
    paper(cv, t)
    leaves(cv, t)
    waxflower(cv, t)
    for i in range(N): tulip(cv, i, t)
    ribbon(cv, t)
    n_air = petals(cv, t)
    cv.ink(g, WORDS, **{**SOFT, 'soft': .32, 'gap': .42,
                        'dark': .86})
    sunshine(g, t)
    rainbow(g, t)
    glow(g, t)
    rain(g, t)
    dew(g, cv, t)
    footer(g)
    n_open = sum(opened(i, t) > .5 for i in range(N))
    label = ('raining' if t < .8 else 'growing' if t < DONE
             else 'sun' if SUN < t < GONE else 'in bloom')
    return dict(grid=g, label=label, bloom=.16, bg=BLACK,
                stats=[('tulips', f'{n_open}/{N}'),
                       ('petals', 6 * n_open),
                       ('falling', n_air)])

# Embedded italic serif font pixels, so no extra font dependency is needed.
_SERIF_MASK = 'c-rln?QX*`2u0!jUwTs4HU=(fnmAe(o%3gEKCrK`F~Ktf000000000000000000000000u6@PH-?PE4(>KHn6q)(4mUq=2~mMz^l*rnINm|sAbP1kh+ciG!r6Lc+aUQU<YMb{EL(%Mf~miZbwKXiYLgW{pI<f6sp{_x}Y(2PcEq<-mqHu}20TrU0!<6v3q`&KmKO*;p5W#^2Y%pHuEwXWfBH0bgD@YL@v5!#umtMskt@~X?TE@5KSm2P<0C1&WV%S(^7=fKdoOY5?-j*8x=npwNwM_pc4v)9$NMVF6mNk($4aho1CQfEYis_E97d5E65mauJ8g>~){$>LfLnZw~HU3HsirqFC%%D&g_tqX_h_o!!0*A!tZx-86&E@Es6hhnT6UE=2SurUm7-cNHZu31!wgN+~4#*z2!b9H&MiLQtFk~b*-3FrBY54e;xdG=Gz;JWOvbXPp&#S<>tvuk{BcMJbkg^|0~dvF)J&;<Yhf15|_v2@n%@h(QpGIkAJzhC`!M_so}N&clS_ocdI^}DqcLdRlRn5V9a(zzXd3Q_95s<!>TD~8I~c)lU49kL>-j;AdYbYgusv^17Lau>w-Y}IAyRG}WwG(~!or)6oR<5XS>hoxFyZ{(-GUpb*ewG!mHwl<7@a7LYo#e_BU)nk3w`}zFE8m>oOxmaoP2*O%j7KP`v*y)ltc0?Mb%T?`cm#(@(&C~?6>KpZA-!!y(QlmyVhr(zkOj_Th%TChe-|Moix=ia5ueiKn2f~KOGk9S}hr<uLY+YBLfWGFaeTkQQS~A|O`BI)=Szfs_;dIq%fqyM*?A29{59+^Uq>q&ky3&?xB~wW!gZY0x#3ttFBwD-Px@Af5`eno&QFhEU?xoBBg|3TKBLDyZ0000000000000000000KKP=`5wE'
_original_flower_frame = frame

def frame(t):
    if t >= 6.0:
        return _original_flower_frame(t - 6.0)
    import base64,zlib
    g = Grid(MODE, CELL)
    original = np.frombuffer(zlib.decompress(base64.b85decode(_SERIF_MASK)), dtype=np.uint8).reshape(g.R,g.C)
    if t < 1.9:
        z = 1 + 2.8*(1-ease_out(t/1.9))
    elif t < 4.2:
        z = 1.
    else:
        z = 1 + 6*ease_out((t-4.2)/1.8)
    rr = np.floor((g.r-g.R/2)/z+g.R/2).astype(int).clip(0,g.R-1)
    cc = np.floor((g.c-g.C/2)/z+g.C/2).astype(int).clip(0,g.C-1)
    source = original[rr,cc]
    reveal = np.clip((t-.08)/1.55,0,1)
    vanish = np.clip((t-4.65)/1.25,0,1)
    h = hash2(rr//2,cc//2,51)
    progress = .82*(cc/g.C)+.18*h
    opacity = np.clip((reveal-progress)*12,0,1)*np.clip((h-vanish)*9,0,1)
    mask = source*opacity
    edge = np.exp(-((reveal-progress)/.075)**2)*(1-opacity)
    spark = (hash2(rr,cc,89)>.86).astype(f32)*edge*source
    # Shallow 3D extrusion: offset copies form a shaded right/bottom side.
    depth = np.zeros_like(mask)
    for dy,dx,strength in ((1,1,.55),(2,2,.35),(3,3,.18)):
        shifted = np.zeros_like(mask)
        shifted[dy:,dx:] = mask[:-dy,:-dx]
        depth = np.maximum(depth, shifted*strength)
    side = np.clip(depth-mask*.7,0,1)
    # Small bevel: top-left edge catches a pale highlight.
    upper = np.zeros_like(mask)
    upper[1:,1:] = mask[:-1,:-1]
    bevel = np.clip(mask-upper,0,1)
    # User-selected palette. The core remains bright; glow stays at 20%.
    def hex_rgb(value):
        return rgb(*(int(value[i:i+2],16)/255 for i in (1,3,5)))
    main = hex_rgb('#FF69B4')
    highlight = hex_rgb('#FF66CC')
    shadow = hex_rgb('#FC5A8D')
    edge_pink = hex_rgb('#F5808E')
    glow_pink = hex_rgb('#FFA6C9')
    halo = np.clip(gaussian_filter(mask,1.65)*1.8,0,1)*(1-np.clip(mask,0,1))
    g.block += halo[...,None]*glow_pink*.20
    g.wash += gaussian_filter(mask,2.8)[...,None]*glow_pink*.08
    g.block += side[...,None]*shadow*.36
    g.block += mask[...,None]*main*.75
    g.rgb += mask[...,None]*highlight*1.10
    g.rgb += bevel[...,None]*edge_pink*.22
    g.rgb += spark[...,None]*glow_pink*.35
    g.ch[side>.12] = ord('.')
    g.ch[mask>.1] = ord('.')
    g.ch[spark>.25] = ord('.')
    return dict(grid=g,label='for my chunni',bloom=.055,bg=BLACK,stats=[])

# ------------------------------------------------------------ play it
# Not part of the scene. It works out every frame(t), writes them into one web page with a small
# painter in it, and opens that page: every letter, as in the reel.
#   python3 tulips.py              draw it and open it in the browser
#   python3 tulips.py --terminal   play it here, as text (Ctrl+C to stop)
#   python3 tulips.py 13.3         print the frame at 13.3 s here, as text

_INK = np.array([int(c, 36) / 70 for c in
                 '044dfge266a62325e9ab9ba7da445657fbeadb9cc88b7gecbedb7b9ea8a858401ac8cb8ca87a9d99cc88897b88886840'])


def _blur(a, rows, cols):
    # a gaussian blur, that many cells wide, of an (R, C, 3) picture
    k = [np.exp(-.5 * ((np.arange(n)[:, None] - np.arange(n)) / s) ** 2) for n, s in zip(a.shape, (rows, cols))]
    k = [m / m.sum(1, keepdims=True) for m in k]
    return k[1] @ np.tensordot(k[0], a, 1)


def _pack(i):
    # frame i as a line of text: its letters, their colours, the blocks and the glow, squeezed
    import base64, json, zlib
    o = frame(i / 30); g = o['grid']
    z = o.get('zoom'); z = [float(v) for v in z] if z is not None and z[0] > 1 else [1.0, g.R / 2, g.C / 2]
    ink = (_INK[g.ch.clip(32, 127).astype(int) - 32] * (g.ch > 32))[..., None]
    lit = g.rgb * ink + g.block * (1 - ink)
    y, x = 10 / g.chh / z[0], 10 / g.cw / z[0]
    glow = _blur(g.wash, .8, .8) + (_blur(lit, y, x) + .7 * _blur(lit, 3.6 * y, 3.6 * x)) * o.get('bloom', .55)
    q = [(np.sqrt(np.clip(a, 0, 4) / 4) * 255 + .5).astype(np.uint8).transpose(2, 0, 1) for a in (g.rgb, g.block, glow)]
    data = zlib.compress(np.concatenate([g.ch[None].astype(np.uint8), *q]).tobytes(), 6)
    hud = [[o.get('label') or '', '']] + [[k, f'{v:,}' if isinstance(v, int) else str(v)] for k, v in o.get('stats', [])]
    letters = int(((g.ch > 32) & (g.rgb.max(-1) > .02)).sum())
    info = dict(R=g.R, C=g.C, w=g.cw, h=g.chh, bg=[float(v) for v in o.get('bg', (0.012, 0.016, 0.03))])
    return base64.b64encode(data).decode(), dict(z=z, hud=hud, letters=f'{letters:,}'), info


# the page; the frames and their notes go where the @@ are
_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>tulips by @ascthitics</title>
<style>
  html, body { margin: 0; height: 100%; background: #000; overflow: hidden; }
  #box { position: absolute; inset: 0; margin: auto; font-family: ui-monospace, Menlo, Consolas, monospace; color: #e1e6f0; }
  canvas { width: 100%; height: 100%; display: block; }
  #hud, #time { position: absolute; font-size: 2.2cqw; line-height: 1.6; white-space: pre; }
  #hud { left: 4.6%; bottom: 3%; } #time { right: 4.6%; top: 2.5%; } i { font-style: normal; color: #969faf; }
  #startScreen { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; background: #000; z-index: 999; }
  #startButton { padding: 18px 58px; border: 0; border-radius: 999px; background: #ff69b4; color: #fff; font-size: 22px; font-weight: 700; letter-spacing: 2px; cursor: pointer; box-shadow: 0 0 35px #ff69b477; }
  #startButton:hover { transform: scale(1.05); }
</style></head><body>
<div id="startScreen"><button id="startButton">START</button></div>
<audio id="music" preload="auto"><source src="@@AUDIO_SRC@@" type="audio/mpeg"></audio>
<div id="box" style="container-type: inline-size"><canvas id="c"></canvas><div id="time"></div><div id="hud"></div></div>
<script id="frames" type="text/plain">@@</script>
<script id="notes" type="application/json">@@</script>
<script>
const $ = id => document.getElementById(id), N = JSON.parse($('notes').textContent), {R, C, w, h, bg, at} = N;
const L = $('frames').textContent.trim().split('\n'), n = L.length, cv = $('c'), gl = cv.getContext('webgl2', {alpha: false});
if (!gl || !window.DecompressionStream) $('hud').textContent = 'This needs an up-to-date browser: Chrome, Edge, Firefox or Safari.';

// one triangle over the whole picture; for each dot of it: which cell, which part of its letter, how much glow
const code = [`#version 300 es
in vec2 p; void main() { gl_Position = vec4(p, 0, 1); }`, `#version 300 es
precision highp float;
uniform highp sampler2D G, A; uniform vec2 S; uniform vec3 Z, B; uniform float K; out vec4 o;
const ivec2 N = ivec2(${C}, ${R});
float at(int k, ivec2 c) { return texelFetch(G, ivec2(c.x, c.y + k * N.y), 0).r; }
vec3 rgb(int k, ivec2 c) { c = clamp(c, ivec2(0), N - 1); vec3 v = vec3(at(k, c), at(k + 1, c), at(k + 2, c)); return 4. * v * v; }
void main() {
  vec2 q = Z.zy + (vec2(gl_FragCoord.x, S.y - gl_FragCoord.y) / S - .5) * vec2(N) / Z.x, e = q - .5, f = fract(e);
  ivec2 c = ivec2(floor(q)), d = ivec2(floor(e)), x = ivec2(1, 0), y = ivec2(0, 1);
  vec3 v = vec3(0);
  if (all(greaterThanEqual(c, ivec2(0))) && all(lessThan(c, N))) {
    float k = floor(at(0, c) * 255. + .5) - 32.;
    vec2 s = vec2(16, 6), g = (vec2(mod(k, 16.), floor(k / 16.)) + clamp(fract(q), .02, .98)) / s;
    float ink = textureGrad(A, g, dFdx(q) / s, dFdy(q) / s).r * step(.5, k) * K;
    v = mix(rgb(4, c), rgb(1, c), ink);
  }
  v += mix(mix(rgb(7, d), rgb(7, d + x), f.x), mix(rgb(7, d + y), rgb(7, d + x + y), f.x), f.y);
  if (Z.x > 1.) v *= clamp((gl_FragCoord.y / S.y - .095) * 29., .1, 1.);
  v += B; o = vec4(v / (1. + v * .15) * 1.08, 1);
}`];
const pr = gl.createProgram();
code.forEach((s, i) => { const h = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER);
  gl.shaderSource(h, s); gl.compileShader(h); gl.attachShader(pr, h); });
gl.linkProgram(pr); gl.useProgram(pr);
if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) console.error(gl.getProgramInfoLog(pr));
const u = k => gl.getUniformLocation(pr, k);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(gl.getAttribLocation(pr, 'p'), 2, gl.FLOAT, false, 0, 0);

// the letters, drawn once on a sheet of 16 x 6
const a = document.createElement('canvas'), aw = 64, ah = Math.round(64 * h / w), g = a.getContext('2d', {willReadFrequently: true});
a.width = 16 * aw; a.height = 6 * ah;
g.fillRect(0, 0, a.width, a.height); g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
g.font = `${ah * .9}px ui-monospace, Menlo, Consolas, monospace`;
for (let k = 1; k < 95; k++) g.fillText(String.fromCharCode(32 + k), (k % 16 + .5) * aw, (Math.floor(k / 16) + .5 + 1 / h) * ah);
// fonts differ in weight: measure a-z, so a heavy one is drawn fainter and the colours stay the reel's
const az = g.getImageData(0, 4 * ah, 16 * aw, 2 * ah).data;
let heavy = 0; for (let k = 0; k < az.length; k += 4) heavy += az[k] / 255 / 26 / aw / ah;
gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.uniform1i(u('A'), 1);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, a); gl.generateMipmap(gl.TEXTURE_2D);
gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.uniform1i(u('G'), 0);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
gl.uniform3fv(u('B'), bg);

// as big as the window allows, sharp on any screen
let shown = -1, t0;
function fit() {
  const k = Math.min(innerWidth / (C * w), innerHeight / (R * h)), b = $('box').style, r = devicePixelRatio || 1;
  b.width = C * w * k + 'px'; b.height = R * h * k + 'px';
  cv.width = Math.round(C * w * k * r); cv.height = Math.round(R * h * k * r); shown = -1;
}
addEventListener('resize', fit); fit();
document.body.style.background = `rgb(${bg.map(v => Math.round(v * 275))})`;

// frames are unpacked a few ahead of the one on screen
const kept = new Map();
async function unpack(i) {
  if (kept.has(i)) return;
  kept.set(i, null);
  const b = Uint8Array.from(atob(L[i]), c => c.charCodeAt(0));
  kept.set(i, new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()));
}
function draw(i, cells) {
  gl.viewport(0, 0, cv.width, cv.height);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, C, 10 * R, 0, gl.RED, gl.UNSIGNED_BYTE, cells);
  gl.uniform2f(u('S'), cv.width, cv.height); gl.uniform3fv(u('Z'), at[i].z);
  gl.uniform1f(u('K'), Math.min(1, Math.sqrt((.06 + .007 * Math.min(12, w * at[i].z[0])) / heavy)));
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  $('time').textContent = 't ' + (i / 30).toFixed(2).padStart(5, '0') + 's';
  $('hud').innerHTML = '@ascthitics\n' + at[i].hud.map(([k, v]) => `<i>${k}</i>${v && ' ' + v}`).join('   ') + `\n<i>letters</i> ${at[i].letters}`;
  shown = i;
}
function tick(now) {
  t0 ??= now;
  const i = Math.floor((now - t0) * .03) % n;
  for (let k = 0; k < 8; k++) unpack((i + k) % n);
  for (const [k, v] of kept) if (v && (k - i + n) % n > 8) kept.delete(k);
  if (i !== shown && kept.get(i)) draw(i, kept.get(i));
  requestAnimationFrame(tick);
}
let started = false;
$('startButton').addEventListener('click', async () => {
  if (started) return;
  const music = $('music');
  const button = $('startButton');
  button.textContent = 'LOADING...';
  button.disabled = true;
  try {
    if (music.readyState < 1) {
      await new Promise((resolve, reject) => {
        music.addEventListener('loadedmetadata', resolve, { once: true });
        music.addEventListener('error', () => reject(new Error('Audio file could not be loaded')), { once: true });
        music.load();
      });
    }
    if (!Number.isFinite(music.duration) || music.duration < 68) {
      throw new Error('The selected song must be at least 1 minute 8 seconds long.');
    }
    music.currentTime = 68;
    await music.play();
    started = true;
    t0 = performance.now();
    $('startScreen').style.display = 'none';
    requestAnimationFrame(tick);
  } catch (error) {
    console.error('Music start error:', error);
    button.textContent = 'TRY AGAIN';
    button.disabled = false;
    alert('Music could not start: ' + error.message);
  }
});
</script></body></html>
"""


def show():
    import json, multiprocessing, os, signal, subprocess, sys, tempfile, webbrowser
    here = os.path.splitext(os.path.abspath(__file__))[0] + '_play.html'
    if not os.access(os.path.dirname(here), os.W_OK): here = os.path.join(tempfile.gettempdir(), os.path.basename(here))
    n, at = max(1, round(DURATION * 30)), []
    for k in ('OMP', 'OPENBLAS', 'MKL', 'VECLIB_MAXIMUM'): os.environ.setdefault(k + '_NUM_THREADS', '1')
    audio_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'song.mp3')
    if not os.path.isfile(audio_path):
        raise FileNotFoundError('song.mp3 was not found. Put song.mp3 beside this Python file and run it again.')
    import base64
    with open(audio_path, 'rb') as audio_file:
        audio_src = 'data:audio/mpeg;base64,' + base64.b64encode(audio_file.read()).decode('ascii')
    page = _PAGE.replace('@@AUDIO_SRC@@', audio_src)
    head, middle, tail = page.split('@@')
    pool = multiprocessing.get_context('spawn').Pool(None, signal.signal, (signal.SIGINT, signal.SIG_IGN))
    try:
        with pool, open(here + '.part', 'w', encoding='utf-8') as f:
            f.write(head)
            for line, note, info in pool.imap(_pack, range(n), 5):
                f.write(line + '\n'); at.append(note)
                print('\rDrawing tulips: %3d%%' % (100 * len(at) / n), end='', flush=True)
            f.write(middle + json.dumps(dict(info, at=at)) + tail)
        os.replace(here + '.part', here)
    except KeyboardInterrupt:
        os.remove(here + '.part'); sys.exit('\nStopped.')
    print('\nDone. It is opening in your browser. To see it again, open this file:\n  ' + here)
    if sys.platform == 'darwin': subprocess.call(['open', here])
    elif os.name == 'nt': os.startfile(here)
    else: webbrowser.open('file://' + here)


# ---- the same, as text in the terminal
def _tone(x):
    x = np.clip(x, 0, None); x = x / (1 + x * .15)        # soft shoulder: bright light stays coloured
    return (np.clip(x * 1.08, 0, 1) * 255).astype(int) // 4 * 4


def _paint(ch, lit, fg, bgc, base):
    # lines of text from what each cell holds: a character, whether it is lit, its colour, the colour under it
    ch, lit, fg, bgc = ch.tolist(), lit.tolist(), fg.tolist(), bgc.tolist()
    out = []
    for i in range(len(ch)):
        s, prev = [base], None
        for j in range(len(ch[i])):
            key = (tuple(fg[i][j]) if lit[i][j] else None, tuple(bgc[i][j]))
            if key != prev:
                s.append('\x1b[48;2;%d;%d;%dm' % key[1] + ('\x1b[38;2;%d;%d;%dm' % key[0] if key[0] else ''))
                prev = key
            s.append(chr(ch[i][j]) if lit[i][j] else ' ')
        out.append(''.join(s) + base + '\x1b[K')
    return out


def _draw(o, cols, rows):
    g = o['grid']
    k = min(1.0, cols / g.C, rows / g.R)                     # shrink to fit, keeping the shape
    R, C = max(1, int(g.R * k)), max(1, int(g.C * k))
    at = np.ix_((np.arange(R) * g.R / R).astype(int), (np.arange(C) * g.C / C).astype(int))
    ch, fg = g.ch[at], _tone(g.rgb[at])
    bg = np.asarray(o.get('bg', (0.012, 0.016, 0.03)), float)
    bgc = _tone(bg + g.wash[at])                             # the soft wash sits under the letter
    base = '\x1b[48;2;%d;%d;%dm' % tuple(_tone(bg))
    return _paint(ch, (ch > 32) & (fg.max(-1) > 8), fg, bgc, base), k < 1


# This scene fills 216 x 143 cells with colour, far more than a terminal has. With room to spare it is
# drawn as the reel draws it, a letter on a block of colour. In a smaller window every character cell
# is split in four (quarter blocks, two colours each), which doubles the detail both ways.
import os
_FOOT = 13                                                   # rows where the reel writes its handle and stats
_QUARTERS = np.array([32, 0x2598, 0x259D, 0x2580, 0x2596, 0x258C, 0x259E, 0x259B,
                      0x2597, 0x259A, 0x2590, 0x259C, 0x2584, 0x2599, 0x259F, 0x2588])
# the old Windows console has no quarter blocks in its font: there, upper and lower halves only
_HALVES = os.name == 'nt' and 'WT_SESSION' not in os.environ and os.environ.get('TERM_PROGRAM') != 'vscode'


def _mean(a, rs, cs, dr, dc):
    # a averaged over the patch of the grid each sample covers (rows rs.., columns cs.., dr x dc cells)
    S = np.zeros((a.shape[0] + 1, a.shape[1] + 1, 3)); S[1:, 1:] = a.cumsum(0, float).cumsum(1)
    r0, c0 = np.floor(rs).astype(int), np.floor(cs).astype(int)
    r1, c1 = np.maximum(np.floor(rs + dr).astype(int), r0 + 1), np.maximum(np.floor(cs + dc).astype(int), c0 + 1)
    n = np.outer(r1 - r0, c1 - c0)[..., None]
    r0, r1, c0, c1 = r0.clip(0, len(a)), r1.clip(0, len(a)), c0.clip(0, a.shape[1]), c1.clip(0, a.shape[1])
    return (S[r1][:, c1] - S[r0][:, c1] - S[r1][:, c0] + S[r0][:, c0]) / n


def _dense(o, cols, rows):
    g = o['grid']
    H0 = g.R - _FOOT                                         # the rows that hold the picture
    k = min(1.0, cols / g.C, rows / H0)                      # shrink to fit, keeping the shape
    R, C = max(1, int(H0 * k)), max(1, int(g.C * k))
    z = o.get('zoom')                                        # a push-in: less of the grid, about (row, col)
    zk, fr, fc = z if z is not None and z[0] > 1 else (1.0, g.R / 2, g.C / 2)
    bg = np.asarray(o.get('bg', (0.012, 0.016, 0.03)), float)
    base = '\x1b[48;2;%d;%d;%dm' % tuple(_tone(bg))
    left = base + ' ' * ((cols - C) // 2)                    # in the middle of the window

    def view(n, m):                                          # n x m samples of what is in view
        rs, cs = fr + (np.arange(n) * H0 / n - g.R / 2) / zk, fc + (np.arange(m) * g.C / m - g.C / 2) / zk
        return rs, cs, H0 / n / zk, g.C / m / zk
    if k * zk >= .85:                                        # room for it: a letter on a block of colour
        rs, cs, dr, dc = view(R, C)
        ri, ci = np.floor(rs).astype(int), np.floor(cs).astype(int)
        seen = np.outer((ri >= 0) & (ri < g.R), (ci >= 0) & (ci < g.C))
        ch = g.ch[np.ix_(ri.clip(0, g.R - 1), ci.clip(0, g.C - 1))] * seen
        fg, bgc = _tone(_mean(g.rgb, rs, cs, dr, dc)), _tone(bg + _mean(g.wash + g.block, rs, cs, dr, dc))
        return [left + s for s in _paint(ch, (ch > 32) & (fg.max(-1) > 8), fg, bgc, base)], False
    ink = (g.ch > 32)[..., None]                             # a block and its letter, as seen from far off
    q = _mean(g.wash + g.block * (1 - .2 * ink) + g.rgb * .2 * ink, *view(2 * R, 2 * C))
    q = q.reshape(R, 2, C, 2, 3).transpose(0, 2, 1, 3, 4).reshape(R, C, 4, 3)    # the four quarters of a cell
    v = np.take_along_axis(q, (q.max(2) - q.min(2)).argmax(-1)[..., None, None], 3)[..., 0]
    lo, hi = v.min(-1, keepdims=True), v.max(-1, keepdims=True)
    on = (v > (lo + hi) / 2) & (hi - lo > .02)               # split on the colour that differs most
    if _HALVES: on[:] = [True, True, False, False]
    n = on.sum(-1)[..., None]
    fg = (q * on[..., None]).sum(2) / np.maximum(n, 1)       # the lit quarters share one colour,
    bgc = (q * ~on[..., None]).sum(2) / np.maximum(4 - n, 1)  # the rest the other
    cells = _paint(_QUARTERS[on @ [1, 2, 4, 8]], on.any(-1), _tone(bg + fg), _tone(bg + bgc), base)
    return [left + s for s in cells], True


def _status(t, small):
    tip = '   (zoom out and the letters appear: Cmd/Ctrl and minus)' if small else ''
    return '\x1b[0m\x1b[K %s  %5.2f s   %s   Ctrl+C to stop%s' % (TITLE, t, '@ascthitics', tip)


def play():
    import os, shutil, sys, time, zlib
    os.system('')                                            # turns on colour in old Windows consoles
    w = sys.stdout.write
    if '--terminal' not in sys.argv:                         # one frame, then exit
        t = float(sys.argv[1]) % DURATION
        size = shutil.get_terminal_size()
        lines, small = _dense(frame(t), size.columns, size.lines - 1)
        w('\n'.join(lines) + '\n' + _status(t, small) + '\n')
        return
    w('\x1b[?25l\x1b[2J')                                    # hide the cursor, clear
    n, kept = max(1, round(DURATION * 30)), {}               # a drawn frame is kept: each pass runs smoother
    start, last = time.perf_counter(), None
    try:
        while True:
            t0 = time.perf_counter()
            i = int((t0 - start) * 30) % n                   # real time, so it keeps the beat
            size = shutil.get_terminal_size()
            if size != last: w('\x1b[0m\x1b[2J'); last = size; kept.clear()
            if i not in kept:
                lines, small = _dense(frame(i / 30), size.columns, size.lines - 1)
                kept[i] = zlib.compress('\n'.join(lines).encode(), 1), small
            pic, small = kept[i]
            w('\x1b[H' + zlib.decompress(pic).decode() + '\n' + _status(i / 30, small))
            sys.stdout.flush()
            time.sleep(max(0, 1 / 30 - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        w('\x1b[0m\x1b[?25h\n')


if __name__ == '__main__':
    import sys
    play() if len(sys.argv) > 1 else show()
