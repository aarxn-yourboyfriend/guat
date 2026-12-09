"""guat.studio — ĐÈN KIM CƯƠNG v2  (chạy trong Blender: Scripting > New > dán > Run Script)
Chỉ dùng numpy (Blender có sẵn). Đơn vị mm. In: đầu 0.4, nét 0.8, layer 0.28.
  • Thân: 1 nét, 120 gân, vát thẳng tới miệng. 1cm cuối mỗi miệng dày vào trong, lòng trụ,
    6 rãnh chữ L (rãnh chữ V) để khoá xoay, có gờ "cạch" + điểm dừng.
  • Đế (x2): đĩa ghép từ các nét mê cung (reaction-diffusion) – kiểu Kowafat: 1 wall, 0 top/bottom, 0 infill.
    6 chân ở viền, lỗ nam châm Ø8.2, ổ đỡ trục.
  • Trục: ống rỗng, gờ xoắn dẫn dây LED.
"""
import numpy as np, math, os, time

P = dict(
    # ---- thân
    H=None, D_target=250.0, R_mouth=52.0, slope=0.85, eq_round=10.0,
    line=0.8, N=120, spr=15, a_max=0.9, curv_k=2.2,
    # ---- texture: 'zz' = nếp gấp nhọn kiểu Kowafat (tường 1 nét gấp zigzag), 'sine' = gân tròn cũ
    tex='wv', wv_N=120, wv_slit=0.6, wv_dmax=1.8, wv_kd=0.28, wv_A=1.2, wv_n=3, wv_rc=0.5, wv_band=-1.0, wv_fade=0.5, wv_seam_k=13, wv_seam_dd=0.8, dz_mid=0.56,  # hàng điểm mỗi 0.56mm (2 lớp in) cho sóng mịn  # 'wv' = bản lá phẳng + khe mảnh, uốn sóng
    zz_N=270, zz_rho=0.45, zz_dmax=1.8, zz_kd=1.2,
    # ---- khớp xoay
    Rb=47.0, U0=6.0, ledge=1.73, taper_L=10.0, taper_s=3.5, taper_E1=99.0, taper_p=3.0,  # bo cong liền (1-t)^3 từ mép trên khoá xoay, về 0.8 trong ~10mm
                     # lòng trụ Ø97 sâu 6.4, gờ trong 60°
    n_lug=6, lug_arc=9.0, lug_out=2.07, twist=20.0, # chân rộng 9mm, nhô 2.2mm từ đĩa (đỉnh chân giữ r 48.8), xoay 20°
    disc_gap=0.2, disc_T=4.76, disc_rec=0.8,        # đĩa lùi vào 0.8mm so với mép miệng
    g_clear=0.2, g_extra=0.33, slot_clear=0.6,      # khe hở
    bump=0.5, bump_every=2,                        # gờ cạch (cấn 0.1 mm), trên 3/6 rãnh
    # ---- đế mê cung
    rd_seed=7, rd_F=0.029, rd_k=0.057, rd_iters=9000, rd_n=500,
    n_lines=3, rib_gap=1.0, edge_w=2.4, bridge_every=10.0, bridge_len=1.6, bridge_h=1.12,   # mỗi nét mê cung = n_lines đường in 0.8 (3 -> 2.4mm)
    # ---- đầu nam châm dẫn điện (DC-906) — 2 cái lưng-đối-lưng trong mỗi đế, 1 cái ở mỗi đầu trục
    mag_d=8.0, mag_h=8.0, mag_fit=0.2, chamber_d=11.0, chamber_h=3.0, hub_od=14.6,
    # ---- trục
    ax_ro=10.0, ax_ri=6.0, cb_depth=3.0, cb_clear=0.2, ax_clear=0.4, led_hole_w=3.5, led_hole_h=6.0,
    fin_pitch=14.0, fin_h=0.8, fin_w=1.6,
    out_dir='~/@guat/KimCuong/3_STL',
)

# =================================================================== mesh helpers
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def grid_faces(R, M, base=0, flip=False):
    j = np.arange(M); jn = (j + 1) % M; out = []
    for i in range(R - 1):
        a0, a1, b0, b1 = base + i * M + j, base + i * M + jn, base + (i + 1) * M + j, base + (i + 1) * M + jn
        out += ([np.stack([a0, a1, b1], 1), np.stack([a0, b1, b0], 1)] if not flip else
                [np.stack([a0, b1, a1], 1), np.stack([a0, b0, b1], 1)])
    return np.concatenate(out)

def ring_faces(A, B, M, flip=False):
    j = np.arange(M); jn = (j + 1) % M
    f = np.concatenate([np.stack([A + j, A + jn, B + jn], 1), np.stack([A + j, B + jn, B + j], 1)])
    return f[:, ::-1] if flip else f

def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)

def orient(V, F):
    return F if volume(V, F) > 0 else F[:, ::-1].copy()

def tube(z0, z1, ri, ro, M=256, nz=2, rfun=None, rifun=None, zs=None):
    zs = np.linspace(z0, z1, nz) if zs is None else np.asarray(zs, float); th = np.linspace(0, 2 * np.pi, M, endpoint=False); R = len(zs)
    RO = np.full((R, M), ro, float) if rfun is None else rfun(th[None, :], zs[:, None]) + 0 * zs[:, None]
    RI = np.full((R, M), ri, float) if rifun is None else rifun(th[None, :], zs[:, None]) + 0 * zs[:, None]
    Z = np.repeat(zs[:, None], M, 1)
    V = np.concatenate([np.stack([RO * np.cos(th), RO * np.sin(th), Z], -1).reshape(-1, 3),
                        np.stack([RI * np.cos(th), RI * np.sin(th), Z], -1).reshape(-1, 3)])
    off = R * M
    F = np.concatenate([grid_faces(R, M), grid_faces(R, M, base=off, flip=True),
                        ring_faces(off, 0, M), ring_faces((R - 1) * M, off + (R - 1) * M, M)])
    return V, orient(V, F)

def arc_box(z0, z1, ri, ro, a0, a1, n=64):
    th = np.linspace(a0, a1, n); pts = []
    for z in (z0, z1):
        for r in (ro, ri):
            pts.append(np.stack([r * np.cos(th), r * np.sin(th), np.full(n, z)], 1))
    V = np.concatenate(pts); L = lambda k, i: k * n + i; F = []
    for i in range(n - 1):
        for a, b, c, d in [(L(0, i), L(0, i + 1), L(2, i + 1), L(2, i)), (L(1, i), L(3, i), L(3, i + 1), L(1, i + 1)),
                           (L(2, i), L(2, i + 1), L(3, i + 1), L(3, i)), (L(0, i), L(1, i), L(1, i + 1), L(0, i + 1))]:
            F += [[a, b, c], [a, c, d]]
    e = n - 1
    F += [[L(0, 0), L(2, 0), L(3, 0)], [L(0, 0), L(3, 0), L(1, 0)], [L(0, e), L(1, e), L(3, e)], [L(0, e), L(3, e), L(2, e)]]
    F = np.array(F); return V, orient(V, F)

def merge(*parts):
    Vs, Fs, o = [], [], 0
    for V, F in parts:
        Vs.append(V); Fs.append(F + o); o += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)

# =================================================================== thân
def profile(z, P):
    H, rm, s0, k = P['H'], P['R_mouth'], P['slope'], P['eq_round']
    a, b = s0 * z, s0 * (H - z)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return rm + (b * (1 - h) + a * h - k * h * (1 - h))

def solve_H(P):
    lo, hi = 100.0, 300.0
    for _ in range(50):
        P['H'] = (lo + hi) / 2
        r = profile(np.linspace(0, P['H'], 2001), P).max() + P['a_max'] + P['line'] / 2
        lo, hi = (P['H'], hi) if 2 * r < P['D_target'] else (lo, P['H'])
    return P['H']

def lug_geom(P):
    """angles (rad) — slot centres, lug half-width, twist"""
    w = P['lug_arc'] / (P['Rb'] - P['disc_gap']) / 2
    return np.arange(P['n_lug']) * 2 * np.pi / P['n_lug'], w, np.radians(P['twist'])

def bayonet_cut(th, u, P, mirror=False):
    """radial cut depth into the mouth bore at angle th, distance u from mouth plane"""
    if mirror: th = -th
    c0, w, tw = lug_geom(P)
    T, rec = P['disc_T'], P['disc_rec']
    uc = rec + T / 2                          # tâm rãnh
    hh = T / 2 + P['g_clear']                 # nửa chiều cao rãnh tại lòng
    dmax = P['lug_out'] + P['g_extra'] - P['disc_gap']   # sâu rãnh tính từ lòng
    vee = np.clip(hh - np.abs(u - uc), 0, dmax)            # tiết diện chữ V 45°
    slot = np.where(u <= uc, dmax, vee)
    cs = np.radians(P['slot_clear'] / P['Rb'] * 180 / np.pi)
    cut = np.zeros(np.broadcast(th, u).shape)
    for k, c in enumerate(c0):
        d = (th - c + np.pi) % (2 * np.pi) - np.pi
        in_slot = np.abs(d) <= w + cs
        in_grv = (d >= -w - cs) & (d <= tw + w + cs)
        g = np.where(in_grv, vee, 0.0)
        if k % P['bump_every'] == 0:              # gờ cạch ngay sau mép sau của chân khi đã khoá
            bc = tw - w - np.radians(1.6); bw = np.radians(0.7)
            bmp = np.clip(1 - np.abs(d - bc) / bw, 0, 1)
            g = np.minimum(g, dmax - P['bump'] * bmp + 0 * g) * (g > 0)
        cut = np.maximum(cut, np.where(in_slot, slot, g))
    return cut


def zz_period(p, d, rho):
    """1 chu kỳ đường tâm tường gấp nếp: đỉnh bo R=rho, chân bo R=rho, chân thẳng ở giữa.
    trả về (s, y) 12 điểm, s in [0,p), y radial (đỉnh = +d/2)."""
    if p <= 4 * rho * 1.003:               # quá hẹp: chỉ còn 2 cung nối nhau (rãnh nông)
        al = np.arcsin(min(1.0, p / (4 * rho)))
        c = d / 2 - rho
        th = np.array([0, al / 3, 2 * al / 3, al])
        q = np.stack([rho * np.sin(th), c + rho * np.cos(th)], 1)
    else:
        c = d / 2 - rho
        M = np.array([p / 4, 0.0]); C1 = np.array([0.0, c])
        v = M - C1; D = np.hypot(*v); g = np.arccos(min(1.0, rho / D)); pv = np.arctan2(v[1], v[0])
        best = None
        for ph in (pv + g, pv - g):
            T = C1 + rho * np.array([np.cos(ph), np.sin(ph)])
            tdir = np.array([np.sin(ph), -np.cos(ph)])
            if np.dot(tdir, M - T) > 0 and (best is None or ph > best): best = ph
        ph = best
        th = np.array([np.pi / 2, (np.pi / 2 + ph) / 2, ph])
        arc = np.stack([rho * np.cos(th), c + rho * np.sin(th)], 1)
        q = np.vstack([arc, M])
    q2 = np.stack([p / 2 - q[::-1, 0], -q[::-1, 1]], 1)[1:]          # nửa sau của nửa chu kỳ (qua điểm M)
    half = np.vstack([q, q2])                                       # đỉnh -> đáy, 7 điểm
    rest = np.stack([p - half[::-1, 0], half[::-1, 1]], 1)[1:-1]    # đáy -> đỉnh kế, bỏ 2 đầu
    return np.vstack([half, rest])

def zz_depth(p, P):
    rho = P['zz_rho']
    if p <= 4 * rho:
        al = np.arcsin(p / (4 * rho)); return 2 * rho * (1 - np.cos(al))
    return min(P['zz_dmax'], 2 * rho + P['zz_kd'] * (p - 4 * rho))

def zz_rows(zs, P):
    """toạ độ đường tâm (x,y) cho từng hàng z — tường gấp nếp, số nếp cố định zz_N."""
    N = P['zz_N']; r = profile(zs, P); X = []; Y = []
    for ri in r:
        p = 2 * np.pi * ri / N; d = zz_depth(p, P)
        q = zz_period(p, d, P['zz_rho'])
        k = np.arange(N)[:, None]
        th = (2 * np.pi * (k + q[None, :, 0] / p) / N).ravel()
        rr = (ri + np.tile(q[:, 1], N))
        X.append(rr * np.cos(th)); Y.append(rr * np.sin(th))
    return np.array(X), np.array(Y)

def wv_period(p, d, P):
    """1 chu kỳ tường 'wv': mặt lá phẳng ở ngoài + khe hẹp gấp vào trong (kẹp tóc).
    trả (s, y): s in [0,p), y radial (mặt lá y=0, đáy khe y=-d)."""
    a = min((P['wv_slit'] + P['line']) / 2, 0.28 * p)   # nửa bề rộng kẹp tóc (đường tâm); gần miệng gân hẹp thì khe hẹp theo
    rc = min(P['wv_rc'], a * 0.9)
    pts = []
    # mặt lá: từ a+rc tới p-a-rc
    for t in np.linspace(a + rc, p - a - rc, 4): pts.append((t, 0.0))
    # bo góc xuống khe
    for t in np.linspace(0, np.pi / 2, 4)[1:]:
        pts.append((p - a - rc + rc * np.sin(t), -rc + rc * np.cos(t)))
    d = max(d, a + rc + 0.15)                       # khe luôn đủ sâu để kẹp tóc không bị lộn
    yb = -(d - a)                                   # tâm đáy tròn
    for t in np.linspace(0, 1, 3)[1:]: pts.append((p - a, -rc + (yb + rc) * t))
    for t in np.linspace(np.pi, 2 * np.pi, 7)[1:-1]:  # đáy bán nguyệt bán kính a, tâm (p, yb)
        pts.append((p + a * np.cos(t), yb + a * np.sin(t)))
    for t in np.linspace(0, 1, 3): pts.append((p + a, yb + (-rc - yb) * t))
    for t in np.linspace(np.pi / 2, 0, 4)[1:-1]:
        pts.append((p + a + rc - rc * np.sin(t), -rc + rc * np.cos(t)))
    q = np.array(pts); q[:, 0] = q[:, 0] - p        # dịch về [-(a+rc).., p-a-rc]
    return q

def wv_rows(zs, P):
    N = P['wv_N']; r = profile(zs, P); X = []; Y = []
    for zi, ri in zip(zs, r):
        p = 2 * np.pi * ri / N; d = min(P['wv_dmax'], P['wv_kd'] * p)
        q = wv_period(p, d, P)
        u = min(zi, P['H'] - zi)                                     # khoảng cách tới miệng gần nhất
        f = float(smoothstep(P['wv_band'], P['wv_band'] + P['wv_fade'], u))   # 0 = viền trơn ở miệng, 1 = đủ khe
        xp = np.linspace(q[0, 0], q[0, 0] + p, len(q) + 1)[:-1]
        q = np.stack([(1 - f) * xp + f * q[:, 0], f * q[:, 1]], 1)
        sh = P['wv_A'] * np.sin(2 * np.pi * P['wv_n'] * zi / P['H'])   # lệch theo số lá
        k = np.arange(N)[:, None]
        th = (2 * np.pi * (k + sh + q[None, :, 0] / p) / N).ravel()
        Q = np.repeat(q[None, :, 1], N, 0)
        ks = P.get('wv_seam_k')
        if ks is not None and P.get('wv_seam_dd', 0) > 0:               # 1 khe sâu hơn -> Bambu đặt đường nối (seam) vào đúng khe này
            qs = wv_period(p, d + P['wv_seam_dd'], P)
            Q[ks] = f * np.interp(np.arange(len(q)), np.arange(len(qs)), qs[:, 1])
        rr = ri + Q.ravel()
        X.append(rr * np.cos(th)); Y.append(rr * np.sin(th))
    return np.array(X), np.array(Y)

def body(P):
    H, N, line = P['H'], P['N'], P['line']
    zend = P['U0'] + max(14, P.get('taper_L', 0) + 2)
    if P.get('tex') in ('zz', 'wv'):
        zs = np.unique(np.concatenate([np.arange(0, zend, 0.28), np.arange(zend, H / 2 - 14, P.get('dz_mid', 2.0)),
                                       np.arange(H / 2 - 14, H / 2 + 14, P.get('dz_mid', 2.0)),
                                       np.arange(H / 2 + 14, H - zend, P.get('dz_mid', 2.0)), np.arange(H - zend, H, 0.28), [H]]))
        zs = zs[np.concatenate([[True], np.diff(zs) > 0.05])]
        x, y = (wv_rows if P['tex'] == 'wv' else zz_rows)(zs, P); M = x.shape[1]
        # pháp tuyến đỉnh = trung bình pháp tuyến 2 cạnh kề (đường cong kín, chạy ngược kim đồng hồ)
        ex, ey = np.roll(x, -1, 1) - x, np.roll(y, -1, 1) - y
        el = np.hypot(ex, ey); enx, eny = ey / el, -ex / el
        nx, ny = enx + np.roll(enx, 1, 1), eny + np.roll(eny, 1, 1)
        L = np.hypot(nx, ny); nx, ny = nx / L, ny / L
        cosh = np.clip(nx * enx + ny * eny, 0.3, 1)          # giữ đúng bề dày ở góc gấp
        h = line / 2 / cosh
    else:
        zs = np.unique(np.concatenate([np.arange(0, zend, 0.2), np.arange(zend, H - zend, 0.6),
                                       np.arange(H - zend, H, 0.2), [H]]))
        M = N * P['spr']; th = np.linspace(0, 2 * np.pi, M, endpoint=False)
        r = profile(zs, P); k = N / r; a = np.minimum(P['a_max'], P['curv_k'] / k ** 2)
        rc = r[:, None] + a[:, None] * np.cos(N * th[None, :])
        drc = -a[:, None] * N * np.sin(N * th[None, :])
        x, y = rc * np.cos(th), rc * np.sin(th)
        dx = drc * np.cos(th) - rc * np.sin(th); dy = drc * np.sin(th) + rc * np.cos(th)
        L = np.hypot(dx, dy); nx, ny = dy / L, -dx / L; h = line / 2
    ox, oy, ix, iy = x + h * nx, y + h * ny, x - h * nx, y - h * ny
    if P.get('tex') == 'wv':                                         # gỡ chỗ offset bị lộn (góc lõm quá gắt)
        ex, ey = np.roll(x, -1, 1) - x, np.roll(y, -1, 1) - y
        for _ in range(6):
            fixed = 0
            for A, B in ((ox, oy), (ix, iy)):
                dx, dy = np.roll(A, -1, 1) - A, np.roll(B, -1, 1) - B
                bad = (dx * ex + dy * ey) <= 0
                if bad.any():
                    nb = np.roll(bad, 1, 1); fixed += int(bad.sum())
                    mx, my = (A + np.roll(A, -1, 1)) / 2, (B + np.roll(B, -1, 1)) / 2
                    A[:] = np.where(bad, mx, np.where(nb, np.roll(mx, 1, 1), A))
                    B[:] = np.where(bad, my, np.where(nb, np.roll(my, 1, 1), B))
            if not fixed: break
    rho = np.hypot(ix, iy); ang = np.arctan2(iy, ix); ix0, iy0 = ix.copy(), iy.copy()
    tgt_all = np.full(len(zs), np.inf)
    rho0 = rho.copy()
    for mirror, u in ((False, zs), (True, H - zs)):
        if P.get('taper_L'):                                       # dày -> mỏng thoải dần, tiếp tuyến êm vào thân 1 nét
            smooth_in = P.get('tex') == 'wv'                       # 'wv': mặt trong đoạn dày trơn tròn (chỉ vòng ngoài đi theo khe)
            base = rho0.max(1) if smooth_in else rho0.mean(1)
            o = np.argsort(u); E0 = max(0.0, float(np.interp(P['U0'], u[o], base[o])) - P['Rb'])
            t = np.clip((u - P['U0']) / P['taper_L'], 0, 1)
            E1 = min(E0, P.get('taper_E1', E0))                    # sau góc bo: thành còn ~0.8+E1*.. rồi mỏng dần
            d = np.clip((u - P['U0']) / P.get('taper_s', 1e-6), 0, 1); sm = d * d * (3 - 2 * d)
            extra = E1 * (1 - t) ** P.get('taper_p', 2.0) + (E0 - E1) * (1 - sm)
        else:
            led = P['Rb'] + P['ledge'] * np.maximum(0, u - P['U0'])
            extra = np.maximum(0, rho0.mean(1) - led)              # gờ trong chạy song song gân -> mỗi lớp 1 vòng liền
        bore = P['Rb'] + bayonet_cut(ang, u[:, None], P, mirror)
        tgt = (base - extra)[:, None] + 0 * rho0 if (P.get('taper_L') and P.get('tex') == 'wv') else rho0 - extra[:, None]
        rho = np.where((u <= P['U0'])[:, None], np.minimum(rho, bore), np.minimum(rho, tgt))
        if P.get('tex') == 'wv' and P.get('taper_L'): tgt_all = np.minimum(tgt_all, np.where(u <= P['U0'], np.inf, base - extra))
    if P.get('tex') == 'wv':
        # đoạn miệng dày: mặt trong = bao trong (envelope) của tường gấp, lấy mẫu theo góc đường tâm (luôn tăng dần)
        # rồi ép vào mặt trơn (tgt) / lòng khoá -> mặt trong trơn tròn, chỉ vòng tường ngoài đi theo khe
        thick = (rho < rho0 - 1e-6).any(1)
        thick |= (np.minimum(zs, H - zs) <= P['U0'])
        angc = np.arctan2(y, x); nb = 7200
        for i in np.where(thick)[0]:
            fx, fy = ix0[i], iy0[i]
            tt = np.linspace(0, 1, 6, endpoint=False)
            sx = (fx[:, None] + (np.roll(fx, -1)[:, None] - fx[:, None]) * tt).ravel()
            sy = (fy[:, None] + (np.roll(fy, -1)[:, None] - fy[:, None]) * tt).ravel()
            sr = np.hypot(sx, sy); sb = ((np.arctan2(sy, sx) + np.pi) / (2 * np.pi) * nb).astype(int) % nb
            env = np.full(nb, np.inf); np.minimum.at(env, sb, sr)
            env = np.minimum(env, np.minimum(np.roll(env, 1), np.roll(env, -1)))
            qb = ((angc[i] + np.pi) / (2 * np.pi) * nb).astype(int) % nb
            r_new = env[qb]
            for mirror, uu in ((False, zs[i]), (True, H - zs[i])):
                if uu <= P['U0']:
                    r_new = np.minimum(r_new, P['Rb'] + bayonet_cut(angc[i], np.full_like(angc[i], uu), P, mirror))
            r_new = np.minimum(r_new, tgt_all[i])
            rho[i] = r_new; ang[i] = angc[i]
    ix, iy = rho * np.cos(ang), rho * np.sin(ang)
    Z = np.repeat(zs[:, None], M, 1); R = len(zs); off = R * M
    V = np.concatenate([np.stack([ox, oy, Z], -1).reshape(-1, 3), np.stack([ix, iy, Z], -1).reshape(-1, 3)])
    F = np.concatenate([grid_faces(R, M), grid_faces(R, M, base=off, flip=True),
                        ring_faces(off, 0, M), ring_faces((R - 1) * M, off + (R - 1) * M, M)])
    ro = np.hypot(ox, oy)
    wall = ro - rho
    info = dict(H=round(H, 2), D=round(2 * ro.max(), 1), min_wall_mouth=round(float(wall[zs < 6].min()), 2),
                thick_until=round(float(zs[(zs < H / 2) & (wall.max(1) > 1.2)].max()), 1))
    return V, orient(V, F), info

# =================================================================== mê cung
def gray_scott(P):
    n = P['rd_n']; rng = np.random.default_rng(P['rd_seed'])
    A = np.ones((n, n)); B = np.zeros((n, n))
    for _ in range(int(n * n / 2200)):
        cx, cy = rng.integers(0, n, 2); s = 3 + rng.integers(0, 6)
        B[max(cx - s, 0):cx + s, max(cy - s, 0):cy + s] = 1.0
    A -= 0.5 * B
    def lap(X):
        r1 = np.roll(X, 1, 0); r2 = np.roll(X, -1, 0)
        return (-X + 0.2 * (r1 + r2 + np.roll(X, 1, 1) + np.roll(X, -1, 1))
                + 0.05 * (np.roll(r1, 1, 1) + np.roll(r1, -1, 1) + np.roll(r2, 1, 1) + np.roll(r2, -1, 1)))
    for _ in range(P['rd_iters']):
        ab2 = A * B * B
        A += lap(A) - ab2 + P['rd_F'] * (1 - A)
        B += 0.5 * lap(B) + ab2 - (P['rd_k'] + P['rd_F']) * B
    return B

def period_px(B):
    n = B.shape[0]; f = np.abs(np.fft.fftshift(np.fft.fft2(B - B.mean())))
    yy, xx = np.indices(B.shape) - n // 2; rr = np.hypot(xx, yy).astype(int)
    prof = np.bincount(rr.ravel(), f.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    return n / (np.argmax(prof[3:n // 2]) + 3)

def blur(X, s):
    r = int(3 * s) + 1; x = np.arange(-r, r + 1); g = np.exp(-x ** 2 / (2 * s * s)); g /= g.sum()
    X = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='wrap'), g, 'valid'), 0, X)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='wrap'), g, 'valid'), 1, X)

def bilinear(B, u, v):
    n = B.shape[0]; i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int); fu, fv = u - i0, v - j0
    i0 %= n; j0 %= n; i1 = (i0 + 1) % n; j1 = (j0 + 1) % n
    return B[i0, j0] * (1 - fu) * (1 - fv) + B[i1, j0] * fu * (1 - fv) + B[i0, j1] * (1 - fu) * fv + B[i1, j1] * fu * fv

def march(G, t):
    """marching squares -> list of closed polylines (grid index coords)"""
    n0, n1 = G.shape; b = (G > t)
    c = (b[:-1, :-1] * 1 | b[:-1, 1:] * 2 | b[1:, 1:] * 4 | b[1:, :-1] * 8)
    def ept(e):                      # e = (kind, i, j): kind 0 horizontal edge (i,j)-(i,j+1), 1 vertical (i,j)-(i+1,j)
        k, i, j = e
        if k == 0: v0, v1, p0, p1 = G[i, j], G[i, j + 1], (i, j), (i, j + 1)
        else: v0, v1, p0, p1 = G[i, j], G[i + 1, j], (i, j), (i + 1, j)
        s = (t - v0) / (v1 - v0 + 1e-12)
        return (p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]))
    T, R, B_, L_ = 0, 1, 2, 3
    table = {1: [(L_, T)], 2: [(T, R)], 3: [(L_, R)], 4: [(R, B_)], 6: [(T, B_)], 7: [(L_, B_)], 8: [(B_, L_)],
             9: [(B_, T)], 11: [(B_, R)], 12: [(R, L_)], 13: [(R, T)], 14: [(T, L_)]}
    nxt = {}
    I, J = np.nonzero((c > 0) & (c < 15))
    for i, j in zip(I.tolist(), J.tolist()):
        cc = int(c[i, j])
        E = {T: (0, i, j), B_: (0, i + 1, j), L_: (1, i, j), R: (1, i, j + 1)}
        if cc in (5, 10):
            mid = (G[i, j] + G[i, j + 1] + G[i + 1, j] + G[i + 1, j + 1]) / 4 > t
            segs = ([(L_, T), (R, B_)] if cc == 5 else [(T, R), (B_, L_)]) if not mid else \
                   ([(L_, B_), (R, T)] if cc == 5 else [(T, L_), (B_, R)])
        else:
            segs = table[cc]
        for s0, s1 in segs:
            nxt[E[s0]] = E[s1]
    loops, seen = [], set()
    for e0 in list(nxt.keys()):
        if e0 in seen: continue
        lp = []; e = e0
        while e not in seen and e in nxt:
            seen.add(e); lp.append(ept(e)); e = nxt[e]
        if len(lp) > 8: loops.append(np.array(lp))
    return loops

def resample(p, step):
    q = np.vstack([p, p[:1]]); seg = np.hypot(*np.diff(q, axis=0).T); s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / step), 12); si = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(si, s, q[:, 0]), np.interp(si, s, q[:, 1])], 1)

def smooth_loop(p, it=3):
    for _ in range(it): p = 0.5 * p + 0.25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0))
    return p

def loop_normals(p):
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return np.stack([t[:, 1], -t[:, 0]], 1)

def ribbon(A, Bp, z0, z1):
    """closed band between 2 parallel loops A,B (same count) extruded z0..z1"""
    n = len(A)
    V = np.concatenate([np.c_[A, np.full(n, z0)], np.c_[Bp, np.full(n, z0)], np.c_[A, np.full(n, z1)], np.c_[Bp, np.full(n, z1)]])
    F = np.concatenate([ring_faces(0, 2 * n, n), ring_faces(3 * n, n, n), ring_faces(n, 0, n), ring_faces(2 * n, 3 * n, n)])
    return V, orient(V, F)

def ribbon_z(A, Bp, zs, clampf=None):
    """closed band between loops A,B extruded through z levels zs; clampf(x,y,z)->(x,y) shapes the lugs"""
    n = len(A); L = len(zs); layers = []
    for z in zs:
        a, b = A, Bp
        if clampf is not None: a, b = clampf(A, z), clampf(Bp, z)
        layers += [np.c_[a, np.full(n, z)], np.c_[b, np.full(n, z)]]
    V = np.concatenate(layers)
    ia = lambda k: 2 * k * n; ib = lambda k: (2 * k + 1) * n
    F = [ring_faces(ia(0), ib(0), n), ring_faces(ib(L - 1), ia(L - 1), n)]   # đáy, nắp
    for k in range(L - 1):
        F += [ring_faces(ia(k + 1), ia(k), n), ring_faces(ib(k), ib(k + 1), n)]
    F = np.concatenate(F)
    return V, orient(V, F)

def extrude_field(S, x0, h, z0, z1):
    """Đùn vùng S>0 (lưới đều bước h) thành khối kín z0..z1. Mép theo marching squares (mượt)."""
    n0, n1 = S.shape
    ins = S > 0
    vid = {}; pts = []; iscross = []
    def corner(i, j):
        k = (i, j, -1, -1)
        if k not in vid: vid[k] = len(pts); pts.append((x0 + i * h, x0 + j * h)); iscross.append(False)
        return vid[k]
    def cross(i0, j0, i1, j1):
        if (i1, j1) < (i0, j0): i0, j0, i1, j1 = i1, j1, i0, j0
        k = (i0, j0, i1, j1)
        if k not in vid:
            a, b = S[i0, j0], S[i1, j1]; t = a / (a - b)
            vid[k] = len(pts); pts.append((x0 + (i0 + t * (i1 - i0)) * h, x0 + (j0 + t * (j1 - j0)) * h)); iscross.append(True)
        return vid[k]
    tris = []; bnd = []
    full = ins[:-1, :-1] & ins[:-1, 1:] & ins[1:, 1:] & ins[1:, :-1]
    some = (ins[:-1, :-1] | ins[:-1, 1:] | ins[1:, 1:] | ins[1:, :-1]) & ~full
    for i in range(n0 - 1):                       # ô đầy -> hình chữ nhật theo dải
        row = full[i]
        if not row.any(): continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for js, je in zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()):
            a, b, c, e = corner(i, js), corner(i + 1, js), corner(i + 1, je), corner(i, je)
            tris += [(a, b, c), (a, c, e)]
    cyc = [(0, 0), (1, 0), (1, 1), (0, 1)]          # ngược chiều kim đồng hồ trong (x=i, y=j)
    def add_poly(pg):
        m = len(pg)
        for k in range(1, m - 1): tris.append((pg[0], pg[k], pg[k + 1]))
        for k in range(m):
            p, q = pg[k], pg[(k + 1) % m]
            if iscross[p] and iscross[q]: bnd.append((p, q))
    I, J = np.nonzero(some)
    for i, j in zip(I.tolist(), J.tolist()):
        cs = [(i + a, j + b) for a, b in cyc]
        vin = [bool(ins[c]) for c in cs]
        if sum(vin) == 2 and vin[0] == vin[2]:
            cen = (S[cs[0]] + S[cs[1]] + S[cs[2]] + S[cs[3]]) > 0
            if not cen:
                for k in range(4):
                    if vin[k]:
                        add_poly([corner(*cs[k]), cross(*cs[k], *cs[(k + 1) % 4]), cross(*cs[(k - 1) % 4], *cs[k])])
                continue
        pg = []
        for k in range(4):
            if vin[k]: pg.append(corner(*cs[k]))
            if vin[k] != vin[(k + 1) % 4]: pg.append(cross(*cs[k], *cs[(k + 1) % 4]))
        add_poly(pg)
    P2 = np.array(pts); nP = len(P2); Tt = np.array(tris); E = np.array(bnd)
    V = np.concatenate([np.c_[P2, np.full(nP, z0)], np.c_[P2, np.full(nP, z1)]])
    Fw = np.concatenate([np.stack([E[:, 0], E[:, 1], E[:, 1] + nP], 1), np.stack([E[:, 0], E[:, 1] + nP, E[:, 0] + nP], 1)])
    F = np.concatenate([Tt[:, ::-1], Tt + nP, Fw])
    return V, orient(V, F)

def lug_mesh(R_in, R_d, a0, a1, T, out, n=40, nz=13):
    """chân chữ V: bán kính ngoài R_d + min(out, z, T-z), hai đầu bo"""
    th = np.linspace(a0, a1, n); zs = np.linspace(0, T, nz)
    ramp = np.minimum(1, np.minimum(th - a0, a1 - th) / (1.2 / R_d))
    ramp = np.sqrt(np.clip(ramp, 0, 1))
    ro = R_d + np.minimum(out, np.minimum(zs, T - zs))[:, None] * ramp[None, :]
    Vo = np.stack([ro * np.cos(th), ro * np.sin(th), np.repeat(zs[:, None], n, 1)], -1).reshape(-1, 3)
    Vi = np.stack([np.full((nz, n), R_in) * np.cos(th), np.full((nz, n), R_in) * np.sin(th), np.repeat(zs[:, None], n, 1)], -1).reshape(-1, 3)
    V = np.concatenate([Vo, Vi]); off = nz * n; F = []
    g = lambda base, r, c: base + r * n + c
    for r in range(nz - 1):
        for c in range(n - 1):
            F += [[g(0, r, c), g(0, r, c + 1), g(0, r + 1, c + 1)], [g(0, r, c), g(0, r + 1, c + 1), g(0, r + 1, c)]]
            F += [[g(off, r, c), g(off, r + 1, c + 1), g(off, r, c + 1)], [g(off, r, c), g(off, r + 1, c), g(off, r + 1, c + 1)]]
    for c in range(n - 1):
        F += [[g(0, 0, c), g(off, 0, c), g(off, 0, c + 1)], [g(0, 0, c), g(off, 0, c + 1), g(0, 0, c + 1)]]
        t = nz - 1
        F += [[g(0, t, c), g(0, t, c + 1), g(off, t, c + 1)], [g(0, t, c), g(off, t, c + 1), g(off, t, c)]]
    for r in range(nz - 1):
        for c in (0, n - 1):
            q = [g(0, r, c), g(0, r + 1, c), g(off, r + 1, c), g(off, r, c)]
            F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] if c == 0 else [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
    F = np.array(F); return V, orient(V, F)

def maze_disc(P, B=None, log=print):
    """Đế kiểu Kowafat: khe mê cung XUYÊN suốt (lọt sáng). Các mảnh được giữ bằng cầu nối nhỏ
    nằm giữa bề dày (P['bridge_len'] mm, cách nhau ~P['bridge_every'] mm dọc khe) -> nhìn 2 mặt vẫn thấy khe liền."""
    c0, w, tw = lug_geom(P)
    R_d = P['Rb'] - P['disc_gap']
    T = P['disc_T']; ew = P['edge_w']; sl = P['rib_gap']
    rh = (P['mag_d'] + P['mag_fit']) / 2
    if B is None:
        t0 = time.time(); B = gray_scott(P); log('reaction-diffusion %.0fs' % (time.time() - t0))
    W = P['n_lines'] * P['line']
    rd_period = 2 * (W + sl)
    per = period_px(B); mmpx = rd_period / per
    Bs = blur(B, 1.2); thr = float(np.median(Bs))
    h = 0.1; xs = np.arange(-R_d - 0.6, R_d + 0.6 + h, h)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    G = bilinear(Bs, X / mmpx + B.shape[0] / 2, Y / mmpx + B.shape[0] / 2) - thr
    gx, gy = np.gradient(G, h)
    Gd = G / np.maximum(np.hypot(gx, gy), 1e-6)                    # ~ khoảng cách (mm) tới bờ hoa văn
    Rr = np.hypot(X, Y)
    dist = np.minimum(R_d - Rr, Rr - rh)                           # >0 trong đĩa
    S_grv = np.minimum(dist, np.maximum(np.abs(Gd) - sl / 2, ew - dist))   # khe xuyên dọc bờ hoa văn; viền liền
    # cầu nối: chọn điểm trên tâm khe, cách nhau >= bridge_every
    # mỗi vòng khe khép kín được gắn >= 2 cầu nối, cách nhau ~bridge_every -> không mảnh nào rời
    Gc = np.where(dist > ew - 0.3, Gd, 1.0)
    pts = []; sp = P['bridge_every']
    for lp in march(Gc, 0.0):
        p = lp * h + xs[0]
        seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T); L = seg.sum()
        n = max(2, int(round(L / sp)))
        s_ = np.concatenate([[0], np.cumsum(seg)])[:-1]
        for t in (np.arange(n) + 0.5) * L / n:
            k = int(np.searchsorted(s_, t)) - 1; q = p[max(k, 0)]
            ii = int(round((q[0] - xs[0]) / h)); jj = int(round((q[1] - xs[0]) / h))
            if dist[ii, jj] > ew + 0.2: pts.append(q)
    pts = np.array(pts).reshape(-1, 2)
    S_mid = S_grv.copy(); br = P['bridge_len'] / 2
    for px, py in pts:
        i0 = int((px - xs[0]) / h); j0 = int((py - xs[0]) / h); r = int(br / h) + 3
        a0, a1, b0, b1 = max(i0 - r, 0), i0 + r + 1, max(j0 - r, 0), j0 + r + 1
        d = br - np.hypot(X[a0:a1, b0:b1] - px, Y[a0:a1, b0:b1] - py)
        S_mid[a0:a1, b0:b1] = np.maximum(S_mid[a0:a1, b0:b1], np.minimum(d, dist[a0:a1, b0:b1]))
    for S in (S_grv, S_mid): S[0, :] = S[-1, :] = S[:, 0] = S[:, -1] = -1
    lh = P.get('layer', 0.28)                                     # cầu nối nằm đúng ranh giới lớp in
    zb0 = round((T / 2 - P['bridge_h'] / 2) / lh + 0.01) * lh; zb1 = zb0 + round(P['bridge_h'] / lh) * lh
    t0 = time.time()
    parts = [extrude_field(S_grv, xs[0], h, 0.0, zb0 + 0.05),
             extrude_field(S_mid, xs[0], h, zb0, zb1),                     # lớp giữa có cầu nối
             extrude_field(S_grv, xs[0], h, zb1 - 0.05, T)]
    for c in c0:
        parts.append(lug_mesh(R_d - ew + 0.3, R_d, c - w, c + w, T, P['lug_out']))
    parts.append(magnet_hub(P))
    V, F = merge(*parts)
    info = dict(W=W, gap=sl, period=rd_period, bridges=len(pts), D_disc=round(2 * R_d, 2),
                tris=len(F), mesh_s=round(time.time() - t0, 1))
    maze_disc.last = (S_grv, S_mid)
    return V, F, info, B

# =================================================================== trục
def hub_top(P):
    """độ cao đỉnh trụ giữ nam châm, tính từ mặt ngoài đế"""
    return 2 * P['mag_h'] + P['chamber_h']

def magnet_hub(P):
    """Trụ giữ 2 đầu nam châm lưng-đối-lưng ở tâm đế:
    nam châm ngoài (z 0..mag_h, mặt hít phẳng với mặt ngoài đế) | khoang hàn | nam châm trong (mặt hít phẳng đỉnh trụ)"""
    T = P['disc_T']; mh = P['mag_h']; r_m = (P['mag_d'] + P['mag_fit']) / 2
    rc = P['chamber_d'] / 2; c0 = mh; c1 = mh + P['chamber_h']; top = hub_top(P)
    zs = np.unique(np.concatenate([np.linspace(T - 0.2, top, 60), [c0, c1]]))
    def rif(t, z):
        up = np.clip(z - c0, 0, None); dn = np.clip(c1 - z, 0, None)
        return np.minimum(r_m + np.minimum(up, dn), rc) + 0 * t      # vát 45° 2 đầu khoang
    return tube(T - 0.2, top, 0, P['hub_od'] / 2, M=180, rifun=rif, zs=zs)

def axis(P):
    """Lõi đèn: ống rỗng, 2 đầu có lỗ bậc ôm trụ nam châm của đế + ổ nam châm; lỗ luồn dây LED ở chân."""
    top = hub_top(P); cb = P['cb_depth']
    L = P['H'] - 2 * (P['disc_rec'] + top) + 2 * cb - P['ax_clear']
    ro, ri, pt, fh, fw = P['ax_ro'], P['ax_ri'], P['fin_pitch'], P['fin_h'], P['fin_w']
    r_cb = P['hub_od'] / 2 + P['cb_clear']; r_m = (P['mag_d'] + P['mag_fit']) / 2
    seat1 = cb + P['mag_h']
    h0 = seat1 + 1.0; h1 = h0 + P['led_hole_h']; hw = P['led_hole_w'] / 2 / ro
    fin0 = h1 + 2.0
    def rfun(t, z):
        ph = (z - pt * t / (2 * np.pi)) % pt; d = np.minimum(ph, pt - ph)
        fin = fh * np.clip(1 - d / (fw / 2), 0, 1)
        return ro + fin * smoothstep(fin0, fin0 + 3, np.minimum(z, L - z))
    def rif(t, z):
        e = np.minimum(z, L - z)                                       # khoảng cách tới đầu gần nhất
        r = np.where(e < cb, r_cb, np.where(e < seat1, r_m, np.minimum(ri, r_m + (e - seat1))))
        tt = (t + np.pi) % (2 * np.pi) - np.pi
        hole = (np.abs(tt) < hw) & (e > h0) & (e < h1)                 # lỗ luồn dây LED (cả 2 đầu)
        return np.where(hole, ro - 0.02, r) + 0 * t
    zs = np.unique(np.concatenate([np.arange(0, L, 0.3), [L, cb, cb + 1e-3, L - cb, L - cb - 1e-3,
                                   h0, h1, L - h0, L - h1]]))
    zs = zs[(zs >= 0) & (zs <= L)]
    V, F = tube(0, L, ri, ro, M=240, rfun=rfun, rifun=rif, zs=zs)
    turns = (L - 2 * (fin0 + 3)) / pt
    return V, F, dict(L=round(L, 2), led_m=round(turns * math.hypot(2 * math.pi * (ro + 0.2), pt) / 1000, 2),
                      hub_top=top, axis_z0=round(P['disc_rec'] + top - cb, 2))

def build_all(log=print, B=None):
    solve_H(P)
    Vb, Fb, ib = body(P); log('Thân', ib)
    Vd, Fd, idd, B = maze_disc(P, B, log); log('Đế', idd)
    Va, Fa, ia = axis(P); log('Trục', ia)
    return (Vb, Fb), (Vd, Fd), (Va, Fa), B

# =================================================================== Blender
def write_stl(path, V, F):
    V = np.asarray(V, np.float32); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('a', '<f4', 3), ('b', '<f4', 3), ('c', '<f4', 3), ('x', '<u2')])
    rec['n'], rec['a'], rec['b'], rec['c'] = n, a, b, c
    with open(path, 'wb') as f:
        f.write(b'guat.studio'.ljust(80, b' ')); f.write(np.uint32(len(F)).tobytes()); f.write(rec.tobytes())

def to_blender(name, V, F, loc, col):
    import bpy
    old = bpy.data.objects.get(name)
    if old: bpy.data.objects.remove(old, do_unlink=True)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', np.asarray(F, np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', (np.arange(len(F)) * 3).astype(np.int32))
    try: me.polygons.foreach_set('loop_total', np.full(len(F), 3, np.int32))
    except Exception: pass
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me); ob.location = loc
    coll = bpy.data.collections.get('KimCuong') or bpy.data.collections.new('KimCuong')
    if coll.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(coll)
    coll.objects.link(ob)
    mat = bpy.data.materials.get(name + '_mat') or bpy.data.materials.new(name + '_mat')
    mat.diffuse_color = col; me.materials.append(mat)
    return ob

def run_blender():
    import bpy
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'; sc.unit_settings.scale_length = 0.001; sc.unit_settings.length_unit = 'MILLIMETERS'
    body_, disc_, axis_, _ = build_all()
    out = os.path.expanduser(P['out_dir']); os.makedirs(out, exist_ok=True)
    H = P['H']; z_in = P['disc_rec']
    to_blender('KC_Than', *body_, (0, 0, 0), (0.16, 0.36, 0.84, 1))
    to_blender('KC_De_duoi', *disc_, (0, 0, z_in), (0.87, 0.29, 0.2, 1))
    ob = to_blender('KC_De_tren', *disc_, (0, 0, H - z_in), (0.87, 0.29, 0.2, 1)); ob.scale = (1, 1, -1)
    to_blender('KC_Truc', *axis_, (0, 0, z_in + hub_top(P) - P['cb_depth']), (0.92, 0.91, 0.88, 1))
    for nm, (V, F) in (('KimCuong_than', body_), ('KimCuong_de_x2', disc_), ('KimCuong_truc', axis_)):
        write_stl(os.path.join(out, nm + '.stl'), V, F)
    print('XONG — STL ở', out)

if __name__ == '__main__':
    try:
        import bpy  # noqa: F401
        run_blender()
    except ImportError:
        print('Chạy trong Blender.')
