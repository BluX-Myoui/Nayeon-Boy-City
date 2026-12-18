# nayeon_puente_pixel_limpio.py  (1080x1920, vertical, 60 fps)
# Nayeon en pixel art caminando hacia la cámara por un puente atirantado,
# con la ciudad de noche detrás. Inspirado en la escena del puente del MV de "BOY".
# Toda la escena está dibujada con código: no necesita ninguna imagen.
# Genera UN vídeo, sin consola:
#   <carpeta>/nayeon_puente_pixel_limpio.mp4   (escena a pantalla completa, en bucle perfecto)
# Uso: python3 nayeon_puente_pixel_limpio.py carpeta_salida [--fps 30]
# Requiere: Python 3.9+, Pillow, numpy y ffmpeg.
# (La versión con la consola "vestíbulo TWICELAND" está en nayeon_puente_pixel.py)

import sys, os, math, subprocess
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

PIX = 6                          # tamaño de cada píxel del dibujo en el vídeo
LW, LH = 180, 320                # lienzo pixel art: 180x320 -> 1080x1920
W, H = LW * PIX, LH * PIX
FPS = 60                         # se puede cambiar con --fps 30
DUR = 30.0                       # segundos

# ---------- cámara: mira a lo largo del puente y retrocede al ritmo de Nayeon ----------
CX, HZ = 90, 180                 # centro y línea del horizonte en el lienzo
F = 220.0                        # distancia focal (px del lienzo)
CAM_H = 0.85                     # altura de la cámara sobre el suelo (m)
DIST = 3.0                       # distancia de la cámara a Nayeon (m)
K = F / DIST                     # px por metro a la distancia de Nayeon
HC = CAM_H * K                   # altura de la cámara en "unidades de personaje"
STEP_A, DUTY = 20.0, 0.6         # medio paso (unidades) y parte del ciclo con el pie apoyado
CICLO = DUR / 28                 # segundos que dura un ciclo de caminar (28 ciclos = 56 pasos)
SPEED = 2 * STEP_A / (DUTY * CICLO) / K      # m/s: el suelo se mueve igual que el pie apoyado
LOOP = SPEED * DUR               # metros recorridos; todo en el puente se repite cada LOOP (bucle perfecto)
POSE_FPS = 60                    # poses por segundo del personaje (12 = animación "a saltos")

DECK_W, RAIL_H = 1.8, 1.15                             # medio ancho del tablero y altura de la barandilla (m)
POST, PLANK, SPOT, BALLOON = LOOP / 13, LOOP / 60, LOOP / 8, LOOP / 3    # separación de postes, tablas, focos y globos
MAST_Z0 = 8.5                    # distancia inicial del primer mástil (m); hay uno cada LOOP metros

def hexrgb(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
def ease(p): p = min(max(p, 0), 1); return p * p * (3 - 2 * p)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0

def wproj(x, y, z):
    # punto del mundo (m): x a la derecha, y hacia arriba, z = distancia a la cámara
    s = F / z
    return CX + x * s, HZ - (y - CAM_H) * s

# ---------- cielo con degradado tramado, luna y estrellas ----------
def build_sky(rng):
    stops = np.array([(4, 6, 20), (7, 10, 32), (11, 16, 46), (18, 22, 62), (30, 28, 78), (48, 34, 92)], float)
    yy, xx = np.mgrid[0:LH, 0:LW]
    g = np.clip(yy / HZ, 0, 1) ** 1.6 * (len(stops) - 1)
    idx = np.clip(np.floor(g + BAYER[yy % 4, xx % 4]), 0, len(stops) - 1).astype(int)
    sky = stops[idx].astype(np.uint8)
    moon = Image.new("L", (LW, LH), 0); d = ImageDraw.Draw(moon)
    d.ellipse([84, 18, 97, 31], fill=255); d.ellipse([88, 15, 101, 28], fill=0)        # luna creciente
    sky[np.asarray(moon) > 0] = (244, 238, 214)
    stars = [(int(rng.integers(0, LW)), int(rng.integers(0, HZ - 60)), rng.uniform(0, 6.28)) for _ in range(46)]
    return sky, stars

# ---------- la ciudad: rascacielos con ventanas encendidas ----------
def build_city(rng):
    sky, stars = build_sky(rng)
    img = sky.copy(); built = np.zeros((LH, LW), bool)
    flick, beacons = [], []
    BASE = HZ + 3
    COOL = [(226, 242, 255), (176, 214, 248), (140, 186, 236), (236, 250, 255)]
    WARM = [(255, 222, 170), (255, 196, 128), (240, 170, 100)]
    TEAL = [(150, 236, 226), (110, 200, 210), (200, 250, 240)]

    def tower(x0, x1, top, body, cols, p, dx=3, dy=3, ww=2, dim=1.0, crown=None, strip=False, beacon=False):
        body = np.array(body)
        img[top:BASE, max(x0, 0):x1] = body; built[top:BASE, max(x0, 0):x1] = True
        if x0 >= 0: img[top:BASE, x0] = np.minimum(body + 12, 255)                       # arista iluminada
        for y in range(top + 3, BASE - 2, dy):
            if rng.random() < 0.10: continue                                          # planta apagada
            on = rng.random() < p
            for x in range(x0 + 2, x1 - ww, dx):
                if rng.random() < 0.35: on = rng.random() < p
                if on and x >= 0:
                    c = np.array(cols[int(rng.integers(len(cols)))]) * dim * rng.uniform(0.6, 1.0)
                    img[y, x:x + ww] = c
                    if rng.random() < 0.035: flick.append((x, y, ww, tuple(c.astype(int)), tuple(body), DUR / (4 * int(2 + rng.uniform(0.7, 2.5) * 3)), rng.uniform(0, 9)))
        if crown: img[top:top + crown, max(x0, 0) + 1:x1 - 1] = (236, 244, 255)        # corona iluminada
        if strip:                                                                     # franja vertical de luz
            xm = (x0 + x1) // 2
            img[top + 14:BASE - 8, xm] = (255, 236, 200); img[top + 14:BASE - 8, xm + 1] = body
        if beacon: beacons.append((min((x0 + x1) // 2, LW - 1), top - 1, rng.uniform(0, 1)))

    x = -4                                                                            # fondo lejano, con bruma
    while x < LW:
        w = int(rng.integers(8, 18)); tower(x, x + w, HZ - int(rng.integers(26, 74)), (22, 26, 64), COOL + WARM, 0.22, dx=3, dy=4, ww=1, dim=0.42)
        x += w + int(rng.integers(0, 4))
    x = -6                                                                            # capa media
    while x < LW:
        w = int(rng.integers(12, 24)); tower(x, x + w, HZ - int(rng.integers(40, 104)), (14, 18, 46), COOL if rng.random() < 0.7 else WARM, 0.36, dx=3, dy=3, ww=1, dim=0.66, beacon=rng.random() < 0.3)
        x += w + int(rng.integers(1, 6))
    # rascacielos principales (delante): torres de cristal con luz fría, una con franja y otra cálida
    tower(-3, 38, 30, (8, 11, 30), COOL, 0.60, dx=3, dy=3, ww=2, beacon=True)
    tower(40, 60, 118, (9, 12, 32), TEAL, 0.45, dx=3, dy=4, ww=2, dim=0.8)
    tower(60, 76, 74, (9, 12, 34), COOL, 0.30, dx=2, dy=4, ww=1, dim=0.8, beacon=True)
    tower(112, 150, 18, (7, 10, 28), COOL, 0.66, dx=3, dy=3, ww=2, crown=4, strip=True)
    tower(152, 184, 108, (12, 12, 30), WARM, 0.62, dx=3, dy=3, ww=2, crown=2, beacon=True)
    tower(134, 154, 132, (8, 10, 26), COOL, 0.30, dx=3, dy=4, ww=1, dim=0.7)
    for cx_, r in ((44, 7), (55, 6), (66, 8), (30, 6), (78, 5)):                       # árboles con luz naranja
        d = Image.new("L", (LW, LH), 0); dr = ImageDraw.Draw(d)
        dr.ellipse([cx_ - r, BASE - r - 5, cx_ + r, BASE + 2], fill=255); m = np.asarray(d) > 0
        yy, xx = np.nonzero(m)
        lit = rng.random(len(yy)) < np.clip((BASE - yy) / (r + 6.0), 0.1, 0.8)
        img[yy, xx] = np.where(lit[:, None], (196, 92, 40), (92, 40, 30)); built |= m
    stars = [s for s in stars if not built[s[1], s[0]]]
    return img, stars, flick, beacons

# ---------- suelo del puente: tablas en perspectiva que se alejan ----------
def build_floor(rng):
    rows = np.arange(HZ + 1, LH)
    zr = (F * CAM_H / (rows - HZ))[:, None]                    # distancia de cada fila del suelo
    xw = (np.arange(LW) + 0.5 - CX)[None, :] * zr / F          # posición lateral en metros
    deck = np.abs(xw) <= DECK_W
    yy, xx = np.mgrid[HZ + 1:LH, 0:LW]
    bay = BAYER[yy % 4, xx % 4]
    edge = np.exp(-(DECK_W - np.abs(xw)) / 0.5) * 2.6 + np.clip(1.2 - (rows[:, None] - HZ) / 26.0, 0, 1.2)
    lvl = np.clip(np.floor(edge + bay), 0, 3).astype(int)      # luz de la barandilla sobre el suelo
    fine = (zr / (rows[:, None] - HZ)) < PLANK * 0.45           # filas donde aún se distinguen las tablas
    base = np.array([(27, 31, 50), (33, 38, 60), (17, 19, 34)], float)            # tabla A, tabla B, junta
    pal = np.clip(base[:, None, :] + np.arange(4)[None, :, None] * np.array([13, 19, 34]), 0, 255).astype(np.uint8)
    out = np.zeros((LH - HZ - 1, LW, 3), np.uint8)             # lo que se ve fuera del puente: agua oscura
    out[:] = (np.linspace(1, 0.45, len(rows))[:, None, None] * np.array([13, 17, 42])).astype(np.uint8)
    for _ in range(150):                                       # reflejos de la ciudad en el agua
        x, y = int(rng.integers(0, LW)), int(abs(rng.normal(0, 16)))
        if y < len(rows) - 3: out[y:y + int(rng.integers(1, 4)), x] = np.array([(120, 160, 220), (220, 150, 90), (90, 120, 190)][int(rng.integers(3))]) * rng.uniform(0.3, 0.8)
    return dict(zr=zr, deck=deck, lvl=lvl, fine=fine, pal=pal, out=out)

def draw_floor(img, FL, dist):
    w = (FL["zr"] - dist) / PLANK                              # el mundo se aleja: w = z - velocidad * t
    n = np.floor(w)
    tone = np.where(FL["fine"], (n % 2).astype(int), 0)
    tone = np.where(FL["fine"] & (w - n < 0.10), 2, tone)       # junta oscura entre tablas
    tone = np.broadcast_to(tone, FL["deck"].shape)
    img[HZ + 1:] = np.where(FL["deck"][..., None], FL["pal"][tone, FL["lvl"]], FL["out"])

# ---------- mástil inclinado y cables (puente atirantado) ----------
def clip_near(a, b, zn=0.9):
    # recorta un segmento 3D para que no pase por detrás de la cámara
    if a[2] < zn and b[2] < zn: return None
    if a[2] < zn: a, b = b, a
    if b[2] < zn:
        k = (a[2] - zn) / (a[2] - b[2]); b = tuple(a[i] + (b[i] - a[i]) * k for i in range(3))
    return a, b

def draw_mast(d, zb):
    haze = min(0.72, max(0.0, (zb - 12) / 70))                 # los mástiles lejanos se funden con el cielo
    def col(c): return tuple(int(v * (1 - haze) + h * haze) for v, h in zip(c, (24, 28, 70)))
    base, top = np.array([-2.75, -0.6, zb]), np.array([-10.5, 31.0, zb - 11.5])
    smax = min(1.0, (zb - 0.9) / 11.5)
    pts = [base + (top - base) * s for s in np.linspace(0, smax, 16)]
    sc = [wproj(*p) for p in pts]; L, R, M = [], [], []
    for i, (p, (x, y)) in enumerate(zip(pts, sc)):
        (xa, ya), (xb, yb) = sc[max(i - 1, 0)], sc[min(i + 1, len(sc) - 1)]
        n = math.hypot(xb - xa, yb - ya) or 1; nx, ny = -(yb - ya) / n, (xb - xa) / n
        hw = 0.44 * F / p[2] * (1 - 0.35 * i / 15)             # el mástil se afina hacia arriba
        L.append((x - nx * hw, y - ny * hw)); R.append((x + nx * hw, y + ny * hw)); M.append((x - nx * hw * 0.25, y - ny * hw * 0.25))
    d.polygon(L + R[::-1], fill=col((150, 168, 216)))          # cara en sombra
    d.polygon(M + R[::-1], fill=col((216, 226, 248)))          # cara iluminada por los focos
    d.line(R, fill=col((250, 252, 255))); d.line(L, fill=col((92, 108, 160)))
    if zb <= 48: draw_cables(d, base, top, zb, col)

def draw_cables(d, base, top, zb, col):
    # diez cables, del mástil al borde del tablero
    for i in range(10):
        s = 0.24 + 0.076 * i      # altura del anclaje
        a = tuple(base + (top - base) * s)
        b = (-DECK_W - 0.12, 0.2, zb + 1.5 + 2.3 * i)
        seg = clip_near(a, b)
        if not seg: continue      # detrás de cámara
        tono = ((96, 112, 162), (128, 144, 192))[i % 2]
        p0, p1 = wproj(*seg[0]), wproj(*seg[1])
        d.line([p0, p1], fill=col(tono))

def draw_masts(d, dist):
    # hay un mástil cada LOOP metros: así el vídeo
    # empieza y acaba igual y se repite sin corte
    for j in (3, 2, 1, 0, -1):        # de lejos a cerca
        zb = MAST_Z0 + j * LOOP + dist
        if 2.0 < zb < 90: draw_mast(d, zb)

# ---------- barandilla con tubos de luz LED ----------
def build_rail():
    im = Image.new("RGBA", (LW, LH), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for sx in (-1, 1):
        for hgt, col in ((0.0, (86, 104, 150)), (0.38, (48, 62, 104)), (0.76, (48, 62, 104)), (RAIL_H, (70, 86, 130))):
            d.line([wproj(sx * DECK_W, hgt, 0.9), wproj(sx * DECK_W, hgt, 400)], fill=col + (255,))
    return im

def draw_rail(d, dist):
    n0 = int(math.floor((0.9 - dist) / POST)) - 1
    for n in range(n0 + 40, n0 - 1, -1):                       # de lejos a cerca
        z0, z1 = n * POST + dist, (n + 1) * POST + dist
        for sx in (-1, 1):
            a, b = max(z0 + 0.16, 0.9), z1 - 0.16
            if b > a:                                          # tubo LED entre dos postes
                zm = (a + b) / 2; th = max(1, int(round(0.075 * F / max(a, 2.2))))
                pa, pb = wproj(sx * DECK_W, RAIL_H, a), wproj(sx * DECK_W, RAIL_H, b)
                if th >= 3: d.line([pa, pb], fill=(150, 182, 255), width=th)
                core = (246, 250, 255) if zm < 22 else (188, 206, 244) if zm < 45 else (128, 150, 206)
                d.line([pa, pb], fill=core, width=max(1, th - 2) if th >= 3 else th)
            if z0 > 0.9:                                       # poste
                th = max(1, int(round(0.09 * F / z0)))
                col = (132, 150, 196) if z0 < 12 else (100, 118, 168) if z0 < 30 else (70, 86, 132)
                d.line([wproj(sx * DECK_W, 0, z0), wproj(sx * (DECK_W + 0.14), RAIL_H + 0.03, z0)], fill=col, width=th)
    for n in range(int(math.floor(-dist / SPOT)), int(math.floor(-dist / SPOT)) + 14):   # focos empotrados en el suelo
        z = n * SPOT + dist + 1.0
        if z < 1.2: continue
        for sx in (-1, 1):
            x, y = wproj(sx * 1.42, 0, z); rx = 0.06 * F / z; ry = max(0.5, rx * CAM_H / z)
            if rx >= 1: d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(255, 244, 214))
            else: d.point((x, y), fill=(214, 212, 204))

# ---------- globos plateados con forma de corazón, atados a la barandilla ----------
def heart(d, cx, cy, size, sway):
    if size < 4:
        d.point([(cx - 1, cy - 1), (cx + 1, cy - 1), (cx - 1, cy), (cx, cy), (cx + 1, cy), (cx, cy + 1)], fill=(172, 184, 212)); return
    pts, hi = [], []
    for k in range(40):
        u = k / 40 * 2 * math.pi
        hx = 16 * math.sin(u) ** 3; hy = -(13 * math.cos(u) - 5 * math.cos(2 * u) - 2 * math.cos(3 * u) - math.cos(4 * u))
        pts.append((cx + hx * size / 32 + sway * (hy + 12) / 30, cy + hy * size / 32))
    d.polygon(pts, fill=(172, 184, 212), outline=(58, 70, 112))
    r = size / 32
    d.polygon([(cx + 2 * r, cy + 12 * r), (cx + 13 * r, cy - 2 * r), (cx + 12 * r, cy - 9 * r), (cx + 9 * r, cy + 3 * r)], fill=(110, 124, 170))   # sombra
    d.line([(cx - 9 * r, cy - 8 * r), (cx - 10 * r, cy - 2 * r)], fill=(255, 255, 255))                                          # brillo
    if size >= 9: d.point([(cx - 6 * r, cy - 10 * r), (cx - 7 * r, cy - 10 * r)], fill=(255, 255, 255))

def draw_balloons(d, dist, t):
    n0 = int(math.floor((1.5 - dist - 4.0) / BALLOON)); w1, w2 = 2 * math.pi * 8 / DUR, 2 * math.pi * 5 / DUR
    for n in range(n0 + 5, n0 - 1, -1):
        z = n * BALLOON + 4.0 + dist
        if z < 1.6: continue
        knot = wproj(DECK_W + 0.1, RAIL_H, z)
        for j, (ox, oy, oz) in enumerate(((-0.34, 2.05, 0.0), (0.28, 2.45, 0.2), (0.02, 1.72, -0.25))):
            bob = 0.06 * math.sin(w1 * t + n % 3 * 2.1 + j * 1.9); sw = 0.05 * math.sin(w2 * t + n % 3 + j * 2.3)
            x, y = wproj(DECK_W + 0.1 + ox + sw, oy + bob, z + oz); size = 0.5 * F / z
            d.line([knot, (x, y + size * 0.4)], fill=(120, 132, 170))
            heart(d, x, y, size, sw * 20)

# ---------- Nayeon: esqueleto sencillo en 3D que se dibuja píxel a píxel ----------
PAL = {k: tuple(hexrgb(c) for c in v.split())
       for k, v in {
    # cada parte: color base, sombra, luz y contorno
    "skin":  "#f4cdb6 #d79f8a #ffe6d6 #6b3b3a",
    # vestido de satén crema y su cola
    "dress": "#efe7cf #c2b795 #fffdf0 #5d5540",
    "train": "#c9bf9f #9d9373 #e2d9bb #4a4433",
    # medias negras, guante morado y bolso rojo
    "tight": "#2b2230 #1a1420 #5c4d66 #0b0810",
    "glove": "#6a2a8e #461a63 #9a55c2 #1f0b2e",
    "bag":   "#cf2340 #8f1229 #f25a6e #3d0612",
    # tacones azules y pelo castaño
    "shoe":  "#2552e6 #1632a0 #6f98ff #08123f",
    "hair":  "#5b3525 #3a2018 #8c5a3c #1c0e0b",
}.items()}

HEAD = [    # la cabeza, dibujada a mano píxel a píxel
    "........ooooooo........",
    "......oohhhhhhhoo......",
    "....oohhhhlllllhhoo....",
    "...ohhhllllhhhlllhho...",
    "..ohhhllhhhhhhhhhlhho..",
    ".ohhhhhhhhhhhhhhhhhhho.",
    ".ohhhhhhhhhhhdshhhhhho.",
    ".ohhhhhhhhhdssshhhhhho.",
    ".ohhhhhhhddsssssdhhhho.",
    ".ohhhhddsssssssssdhhho.",
    ".ohhddssssssssssssdhho.",
    ".ohhdsbbbsssssbbbsdhho.",
    ".ohhdsssssssssssssdhho.",
    ".ohhdoooosssssoooodhho.",
    ".ohhdsweessssssweedhho.",
    ".ohhdseeessssseeesdhho.",
    ".ohhdccsssssssssccdhho.",
    ".ohhdsssssstssssssdhho.",
    ".ohhdsssspssspssssdhho.",
    ".ohhdkssssmmmsssskdhho.",
    ".ohhddkssssnsssskddhho.",
    ".ohhdddkssssssskdddhho.",
    ".ohhddddkktttkkddddhho.",
]

HEAD_COL = {k: hexrgb(v) for k, v in {"o": "#1c0e0b", "h": "#5b3525", "d": "#3a2018", "l": "#93603f", "s": "#f6d2bc",
            "t": "#dba48e", "k": "#8a5648", "b": "#7a4a38", "e": "#3a1d18", "w": "#ffffff", "c": "#f7a9a4",
            "m": "#d4475f", "p": "#b8324c", "n": "#e8798a"}.items()}

def proj(x, h, z=0.0):
    # punto del personaje (1 unidad = 1 px a su distancia); z > 0 = hacia la cámara
    s = F / (F - z)
    return CX + x * s, HZ - (h - HC) * s, s

class Sprite:
    def __init__(self):
        self.rgb = np.zeros((LH, LW, 3), np.uint8); self.a = np.zeros((LH, LW), bool)

    def part(self, fn, pal, rim=True, outline=True):
        # dibuja una pieza: contorno, color base, luz en el borde izquierdo y sombra en el derecho
        im = Image.new("1", (LW, LH), 0); fn(ImageDraw.Draw(im)); m = np.asarray(im)
        base, shade, light, line = PAL[pal] if isinstance(pal, str) else pal
        if outline:
            d = m.copy(); d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
            o = d & ~m; self.rgb[o] = line; self.a |= o
        self.rgb[m] = base; self.a |= m
        if rim:
            left = m.copy(); left[:, 1:] &= ~m[:, :-1]
            right = m.copy(); right[:, :-1] &= ~m[:, 1:]
            r2 = right.copy(); r2[:, :-1] |= right[:, 1:]; r2 &= m
            self.rgb[r2] = shade; self.rgb[left & ~r2] = light
        return m

    def px(self, pts, col, clip=None):
        for x, y in pts:
            x, y = int(round(x)), int(round(y))
            if 0 <= x < LW and 0 <= y < LH and (clip is None or clip[y, x]):
                self.rgb[y, x] = col; self.a[y, x] = True

HAND = ["sssss.", "ssssst", "ssssst", "sdsds.", "sdsds.", "..s..."]      # mano relajada: tres dedos a la vista y el pulgar
FIST = [".ggggg", "gggggg", "gglglg", ".gdgdg", ".gdgdg"]                # puño del guante que sujeta el bolso

def stamp(S, rows, x, y, cols, line):
    # pega un dibujo de píxeles hecho a mano, con su contorno
    pts = [(int(round(x)) + c, int(round(y)) + r, ch) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch != "."]
    S.part(lambda d: d.point([(a, b) for a, b, _ in pts], fill=1), (line,) * 4, rim=False)
    for a, b, ch in pts: S.px([(a, b)], cols[ch])

def limb(d, p0, p1, w0, w1):
    # segmento con grosor variable y extremos redondeados
    (x0, y0), (x1, y1) = p0, p1
    n = math.hypot(x1 - x0, y1 - y0) or 1; nx, ny = -(y1 - y0) / n, (x1 - x0) / n
    d.polygon([(x0 + nx * w0 / 2, y0 + ny * w0 / 2), (x1 + nx * w1 / 2, y1 + ny * w1 / 2),
               (x1 - nx * w1 / 2, y1 - ny * w1 / 2), (x0 - nx * w0 / 2, y0 - ny * w0 / 2)], fill=1)
    for (x, y), w in ((p0, w0), (p1, w1)): d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=1)

def ik(hip, ankle, l1, l2):
    # rodilla de una pierna de dos huesos vista de lado (z, altura); se dobla hacia delante
    dz, dh = ankle[0] - hip[0], ankle[1] - hip[1]; d = math.hypot(dz, dh)
    if d > l1 + l2 - 0.01: k = (l1 + l2 - 0.01) / d; dz, dh, d = dz * k, dh * k, l1 + l2 - 0.01
    ang = math.atan2(dz, -dh) + math.acos(max(-1, min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    return (hip[0] + l1 * math.sin(ang), hip[1] - l1 * math.cos(ang)), (hip[0] + dz, hip[1] + dh)

def leg_pose(p):
    # dónde está el pie en cada momento del paso:
    # apoyado (va hacia atrás) o en el aire (vuelve)
    p %= 1.0
    if p < DUTY:
        u = p / DUTY                  # pie apoyado
        z = STEP_A * (1 - 2 * u)
        talon = 5.0 * ease((u - 0.65) / 0.35)
        return z, 0.0, talon, 0.0, 0.0
    s = (p - DUTY) / (1 - DUTY)       # pie en el aire
    z = STEP_A * (-1 + 2 * ease(s))
    sube = 5.0 * math.sin(math.pi * s) ** 1.2
    talon = 5.0 * (1 - ease(s / 0.5))
    punta = math.sin(math.pi * min(1, s * 1.25)) * 0.9
    return z, sube, talon, punta, math.sin(math.pi * s)

def draw_nayeon(phi):
    S = Sprite(); tau = 2 * math.pi
    bob = 1.3 * math.cos(2 * tau * (phi - 0.3))                 # sube y baja dos veces por ciclo
    sway = 2.0 * math.cos(tau * (phi - 0.3))                    # la cadera va hacia la pierna apoyada
    tilt = 0.9 * math.cos(tau * (phi - 0.3))
    sh_sway = -0.7 * math.cos(tau * (phi - 0.3))                # los hombros, al contrario
    lag = math.cos(tau * (phi - 0.42)); lag2 = math.cos(tau * (phi - 0.55))    # el pelo y la tela van con retraso
    def P(x, h, z=0.0): return proj(x, h, z)[:2]

    legs = []                                                   # ---------- piernas ----------
    for sign, p in ((+1, phi), (-1, phi + 0.5)):
        z, lift, heel, pitch, side = leg_pose(p)
        hx = sway + sign * 5.6; hip = (0.0, 69.0 + bob + sign * tilt)
        knee, ank = ik(hip, (z, 9.0 + lift + heel), 30.0, 31.0)
        fx = sway * 0.4 + sign * (2.6 + 2.0 * side)             # pisa casi en línea, como en una pasarela
        legs.append(dict(sign=sign, z=z, hip=(hx, hip[1], 0.0), knee=((hx + fx) / 2 + sign * 0.9, knee[1], knee[0]),
                         ank=(fx, ank[1], ank[0]), pitch=pitch, lift=lift))
    legs.sort(key=lambda L: L["z"])                             # primero la pierna de atrás

    tx = sway - 5 + 0.5 * lag                                   # ---------- cola del vestido ----------
    S.part(lambda d: d.polygon([P(tx - 4, 80, -6), P(tx + 5, 80, -6), P(tx + 4 + 1.5 * lag, 52, -8),
                                P(tx + 1.5 + 2.5 * lag2, 30, -9), P(tx - 2.5 + 2.5 * lag2, 25, -9),
                                P(tx - 6 + 1.5 * lag, 52, -8)], fill=1), "train")

    hx0 = sh_sway * 0.6                                         # ---------- pelo por detrás ----------
    X = int(round(CX + hx0)); Y0 = int(round(HZ - (133 + bob - HC)))           # esquina de la cabeza
    S.part(lambda d: d.polygon([(X - 9, Y0 + 14), (X + 9, Y0 + 14), (X + 11.5 + 0.5 * lag, Y0 + 30), (X + 11 + 1.0 * lag, Y0 + 40),
                                (X + 8 + 1.4 * lag2, Y0 + 45), (X + 3 + 1.4 * lag2, Y0 + 42), (X - 9 + 1.4 * lag2, Y0 + 52),
                                (X - 14 + 1.0 * lag, Y0 + 46), (X - 12.5 + 0.5 * lag, Y0 + 30)], fill=1), "hair")

    for L in legs:
        s_h, s_k, s_a = (proj(*L[k])[2] for k in ("hip", "knee", "ank"))
        ph, pk, pa = P(*L["hip"]), P(*L["knee"]), P(*L["ank"])
        m = S.part(lambda d: (limb(d, ph, pk, 10.5 * s_h, 7.0 * s_k), limb(d, pk, pa, 6.8 * s_k, 3.4 * s_a)), "tight")
        S.px([(pk[0] - 1, pk[1] + i) for i in range(-2, 2)], PAL["tight"][2], m)             # brillo de la rodilla
        ax, ah, az = L["ank"]; c, s_ = math.cos(L["pitch"]), math.sin(L["pitch"])
        down = L["lift"] < 0.3                                  # tacón azul: del empeine a la punta
        pt = P(ax, 0.0 if down else ah - 9.0 * c - 7.0 * s_, az + 12 * c - 9 * s_)
        mid = (pa[0] + (pt[0] - pa[0]) * 0.45, pa[1] + (pt[1] - pa[1]) * 0.45)
        hl0, hl1 = P(ax, ah - 1, az - 3), P(ax, 0.0 if down else ah - 9, az - 4 - 6 * s_)
        S.part(lambda d: d.line([hl0, hl1], fill=1), (PAL["shoe"][1],) * 3 + (PAL["shoe"][3],), rim=False)
        S.part(lambda d: d.polygon([(pa[0] - 1.6 * s_a, pa[1]), (pa[0] + 1.6 * s_a, pa[1]), (mid[0] + 2.4 * s_a, mid[1]),
                                    (mid[0] - 2.4 * s_a, mid[1])], fill=1), "tight", outline=False)
        S.part(lambda d: d.polygon([(mid[0] - 2.6 * s_a, mid[1]), (mid[0] + 2.6 * s_a, mid[1]),
                                    (pt[0] + 0.4, pt[1] + 2.0), (pt[0] - 0.4, pt[1] + 2.0)], fill=1), "shoe")

    def arm(sign, swing, bend):                                 # ---------- brazos ----------
        sx = sh_sway + sign * 12.5; sh = (sx, 103.0 + bob - sign * tilt * 0.5, 0.0)
        out = max(4.8, 18.2 + 1.25 * sign * sway - sign * sx)   # la mano siempre deja un hueco con la cadera, aunque esta se balancee
        el = (sx + sign * out * 0.5, sh[1] - 20 * math.cos(swing), 20 * math.sin(swing))
        wr = (sx + sign * out, el[1] - 18 * math.cos(swing + bend), el[2] + 18 * math.sin(swing + bend))
        return sh, el, wr, (wr[0], wr[1] - 4.5 * math.cos(swing + bend), wr[2] + 4.5 * math.sin(swing + bend))
    sw = math.cos(tau * phi)                                    # cada brazo va al contrario que su pierna
    aL = arm(-1, 0.40 * sw, 0.16 + 0.22 * max(sw, 0)); aR = arm(+1, -0.14 * sw - 0.04, 0.18)
    def bare(a):
        sh, el, wr, hd = (P(*q) for q in a)
        S.part(lambda d: (limb(d, sh, el, 4.2, 3.6), limb(d, el, wr, 3.6, 2.6)), "skin")
        sk = PAL["skin"]; stamp(S, HAND, wr[0] - 2, wr[1], {"s": sk[0], "d": sk[1], "t": sk[2]}, sk[3])     # mano con dedos
    back_first = aL[3][2] < 0                                   # el brazo que va por detrás se dibuja antes
    if back_first: bare(aL)
    sh, el, wr, hd = (P(*q) for q in aR)                        # brazo con el guante morado largo
    S.part(lambda d: limb(d, sh, el, 4.4, 4.0), "skin")
    mid = (sh[0] + (el[0] - sh[0]) * 0.5, sh[1] + (el[1] - sh[1]) * 0.5)
    S.part(lambda d: (limb(d, mid, el, 4.8, 4.4), limb(d, el, wr, 4.4, 3.4)), "glove")
    hd = (wr[0], wr[1] + 4)                                     # el puño queda justo debajo de la muñeca

    bb = bob; wx = (sway + sh_sway) / 2; hemx = sway * 1.25      # ---------- cuello y vestido ----------
    S.part(lambda d: (d.rectangle([X - 2, Y0 + 21, X + 2, Y0 + 27], fill=1),
                      d.polygon([P(sh_sway - 9, 106.5 + bb), P(sh_sway + 9, 106.5 + bb), P(sh_sway + 6, 103 + bb), P(sh_sway - 6, 103 + bb)], fill=1)), "skin", rim=False)
    S.px([(X - 2 + i, Y0 + 23) for i in range(5)], PAL["skin"][1])
    hemL = 57 + (1.2 if legs[-1]["sign"] < 0 else 0); hemR = 57 + (1.2 if legs[-1]["sign"] > 0 else 0)   # la pierna de delante sube el bajo
    md = S.part(lambda d: d.polygon([
        P(sh_sway - 11.5, 106 + bb), P(sh_sway - 5, 107.5 + bb), P(sh_sway, 105.5 + bb), P(sh_sway + 5, 107.5 + bb),
        P(sh_sway + 12, 107.5 + bb), P(sh_sway + 17, 106 + bb), P(sh_sway + 13.5, 100 + bb), P(sh_sway + 10, 96 + bb),     # hombro en pico
        P(wx + 7.5, 86 + bb), P(sway + 12, 72 + bb), P(hemx + 12, hemR + bb), P(hemx + 2, hemR - 0.8 + bb),
        P(hemx - 12, hemL + bb), P(sway - 12, 72 + bb), P(wx - 7.5, 86 + bb), P(sh_sway - 10, 96 + bb), P(sh_sway - 12.5, 102 + bb)], fill=1), "dress")
    Dk, Lt = PAL["dress"][1], PAL["dress"][2]
    yy, xx = np.nonzero(md)
    for y in range(yy.min(), yy.max() + 1):                     # sombra a la derecha y brillo de satén a la izquierda
        row = xx[yy == y]; x0, x1 = row.min(), row.max(); xl = x0 + int((x1 - x0) * 0.30)
        S.px([(x1 - 1, y), (x1 - 2, y)] + ([(x1 - 3, y)] if (y + x1) % 2 else []), Dk, md)
        if y % 7 != 3: S.px([(xl, y), (xl + 1, y)], Lt, md)
    S.px([P(wx + 6.5 - i, 81 - i * 0.6 + bb) for i in range(9)], Dk, md)                    # arruga de la cintura
    S.px([P(sh_sway + 9 - i * 0.8, 103 - i * 1.5 + bb) for i in range(2, 9)], Dk, md)       # pliegue del hombro
    hem = np.zeros_like(md); hem[:-1] = md[:-1] & ~md[1:]; S.rgb[hem] = Dk                   # sombra del bajo

    bsw = 1.6 * lag; bx, by = hd[0] + bsw * 0.6 + 1.5, hd[1] + 7        # ---------- bolso rojo, colgando de la mano ----------
    S.part(lambda d: (d.line([(hd[0] - 1, hd[1]), (bx - 4, by)], fill=1), d.line([(hd[0] + 1, hd[1]), (bx + 4, by)], fill=1)),
           (PAL["bag"][1],) * 3 + (PAL["bag"][3],), rim=False)
    mb = S.part(lambda d: d.polygon([(bx - 5.5 + bsw * 0.3, by), (bx + 5.5 + bsw * 0.3, by), (bx + 7 + bsw, by + 11), (bx - 7 + bsw, by + 11)], fill=1), "bag")
    S.px([(bx + bsw * 0.5, by + 4)], (255, 214, 150), mb)                                   # cierre dorado
    S.px([(bx - 4 + bsw * 0.4 + i, by + 2) for i in range(3)], PAL["bag"][2], mb)
    gl = PAL["glove"]; stamp(S, FIST, wr[0] - 3, wr[1], {"g": gl[0], "d": gl[1], "l": gl[2]}, gl[3])   # el puño, por encima del asa

    def locks(d):                                               # ---------- mechones largos y cabeza ----------
        d.polygon([(X - 10, Y0 + 16), (X - 6.5, Y0 + 16), (X - 6.5 + 0.5 * lag, Y0 + 30), (X - 7.5 + 1.0 * lag, Y0 + 38),
                   (X - 9 + 1.6 * lag2, Y0 + 47), (X - 12.5 + 1.6 * lag2, Y0 + 44), (X - 12 + 1.0 * lag, Y0 + 36), (X - 11 + 0.5 * lag, Y0 + 30)], fill=1)
        d.polygon([(X + 7.5, Y0 + 16), (X + 10, Y0 + 16), (X + 10.5 + 0.5 * lag, Y0 + 28), (X + 11 + 1.0 * lag, Y0 + 33),
                   (X + 9.5 + 1.2 * lag2, Y0 + 36), (X + 8 + 0.8 * lag, Y0 + 30)], fill=1)
    ml = S.part(locks, "hair", rim=False)
    for i in range(24):
        if i % 8 < 5: S.px([(X - 10 + 1.2 * lag * i / 24, Y0 + 23 + i)], PAL["hair"][2], ml)
        if i % 7 < 4: S.px([(X - 7.5 + 1.2 * lag * i / 24, Y0 + 24 + i)], PAL["hair"][1], ml)
        if i < 12 and i % 6 < 4: S.px([(X + 9.5 + 1.0 * lag * i / 12, Y0 + 23 + i)], PAL["hair"][2], ml)
    for r, row in enumerate(HEAD):
        for c, ch in enumerate(row):
            if ch != ".": S.px([(X - 11 + c, Y0 + r)], HEAD_COL[ch])
    if not back_first: bare(aL)
    return S

# ---------- la escena completa en pixel art (180x320) ----------
G = {}
def scene(t):
    dist = SPEED * t                                            # metros que ha retrocedido la cámara
    img = G["city"].copy()
    for x, y, ph in G["stars"]:                                 # estrellas que titilan
        b = 0.5 + 0.5 * math.sin(2 * math.pi * 11 * t / DUR + ph * 5)
        img[y, x] = (np.array([190, 204, 255]) * (0.35 + 0.65 * b)).astype(np.uint8)
    for x, y, ww, on, off, per, ph in G["flick"]:               # ventanas que se apagan y se encienden
        img[y, x:x + ww] = on if int(t / per + ph) % 4 else off
    for x, y, ph in G["beacons"]:                               # balizas rojas de las azoteas
        img[y, x] = (255, 60, 60) if (t * 24 / DUR + ph) % 1 < 0.55 else (90, 20, 30)
    px_ = int(LW + 6 - t * 9.5)                                 # un avión cruza el cielo
    if 0 <= px_ < LW: img[12, px_] = (255, 255, 255) if int(t * 2.5) % 2 else (255, 70, 70)
    draw_floor(img, G["floor"], dist)
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    draw_masts(d, dist)
    im.paste(G["rail"], (0, 0), G["rail"])
    draw_rail(d, dist)
    draw_balloons(d, dist, t)
    S = draw_nayeon(math.floor(t * POSE_FPS + 1e-6) / POSE_FPS / CICLO % 1.0)
    im.paste(Image.new("RGB", (LW, LH), (12, 13, 24)), (0, 0), G["shadow"])               # sombra a los pies
    return im, Image.fromarray(S.rgb), Image.fromarray((S.a * 255).astype(np.uint8))

def bloom(im):
    # resplandor suave de las luces: se calcula en pequeño y se amplía (rápido)
    bright = im.point(lambda v: max(0, v - 180) * 2.6)
    a = bright.filter(ImageFilter.GaussianBlur(1.5)); b = bright.filter(ImageFilter.GaussianBlur(6)).point(lambda v: v * 1.5)
    return ImageChops.add(a.point(lambda v: v * 0.45), b)

# ---------- montaje de cada fotograma ----------
def setup(fps):
    global FPS
    FPS = fps
    rng = np.random.default_rng(1122)
    G["city"], G["stars"], G["flick"], G["beacons"] = build_city(rng)
    G["floor"] = build_floor(rng); G["rail"] = build_rail()
    sh = Image.new("L", (LW, LH), 0); ImageDraw.Draw(sh).ellipse([CX - 19, HZ + HC - 3, CX + 19, HZ + HC + 5], fill=150)
    yy, xx = np.mgrid[0:LH, 0:LW]; G["shadow"] = Image.fromarray(np.where((yy + xx) % 2 == 0, np.asarray(sh), np.asarray(sh) // 2).astype(np.uint8))
    y, x = np.mgrid[0:H // 8, 0:W // 8]                          # viñeta: bordes un poco más oscuros
    v = np.hypot((x - W / 16) / (W / 16 * 1.25), (y - H / 16) / (H / 16 * 1.15))
    G["vig"] = Image.fromarray((np.clip(1.06 - 0.42 * v ** 2.2, 0.5, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR).convert("RGB")

def compose(im, spr, alpha):
    big = im.resize((W, H), Image.NEAREST)                       # píxeles nítidos
    big = ImageChops.add(big, bloom(im).resize((W, H), Image.BICUBIC))
    big.paste(spr.resize((W, H), Image.NEAREST), (0, 0), alpha.resize((W, H), Image.NEAREST))
    return ImageChops.multiply(big, G["vig"]).tobytes()          # sin fundidos: es un bucle perfecto

def render(i):
    return compose(*scene(i / FPS))

def main(out_dir, fps):
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "nayeon_puente_pixel_limpio.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slower",
                           "-crf", "10", "-x264-params", "aq-mode=3:aq-strength=0.9",
                           "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = int(round(fps * DUR))
    with Pool(os.cpu_count(), initializer=setup, initargs=(fps,)) as pool:
        for i, frame in enumerate(pool.imap(render, range(n), chunksize=2)):
            ff.stdin.write(frame)
            if i % fps == 0: print(f"  {i}/{n} fotogramas", flush=True)
    ff.stdin.close(); ff.wait()
    print("listo:", out)

if __name__ == "__main__":
    args = sys.argv[1:]
    fps = FPS
    if "--fps" in args:
        j = args.index("--fps"); fps = int(args[j + 1]); del args[j:j + 2]
    main(args[0], fps)
