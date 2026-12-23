import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

path = sys.argv[1] if len(sys.argv) > 1 else ""
if not os.path.exists(path):
    raise SystemExit("" % path)
dat = np.load(path)
rho = dat["rho_f"]
psi = dat["psi_f"] if "psi_f" in dat.files else None
N = rho.shape[0]
L = float(os.environ.get("L", 32.0))
dx = L / N
os.makedirs("", exist_ok=True)

cmap_life = LinearSegmentedColormap.from_list(
    "]
)

try:
    from scipy.ndimage import label as cc_label
except ImportError:
    def cc_label(mask):
        """"""
        lab = np.zeros(mask.shape, dtype=np.int32)
        cur = 0
        idxs = np.argwhere(mask)
        idx_set = set(map(tuple, idxs))
        for seed in map(tuple, idxs):
            if lab[seed] != 0:
                continue
            cur += 1
            stack = [seed]
            lab[seed] = cur
            while stack:
                i, j, k = stack.pop()
                for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                          (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nb = (i + d[0], j + d[1], k + d[2])
                    if nb in idx_set and lab[nb] == 0:
                        lab[nb] = cur
                        stack.append(nb)
        return lab, cur

def to_phys(ijk):
    return ijk * dx - L / 2

thr = np.percentile(rho, 97.0)
mask = rho > thr
lab, ncomp = cc_label(mask)
sizes = np.bincount(lab.ravel())[1:]
order = np.argsort(sizes)[::-1]
keep = [i + 1 for i in order[:24] if sizes[i] >= 8]

fig = plt.figure(figsize=(15, 6))
for pi, (elev, azim, lab_v) in enumerate(
    [(25, 45, "diagonal"), (25, -45, "diagonal oposta"), (90, -90, "de cima")], 1
):
    ax = fig.add_subplot(1, 3, pi, projection="3d")
    for ci, comp in enumerate(keep):
        pts = to_phys(np.argwhere(lab == comp).astype(float))
        col = cmap_life(0.15 + 0.8 * (ci / max(len(keep) - 1, 1)))
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=14, color=col,
                   alpha=0.75, linewidths=0)
        if len(pts) >= 4:
            rest = list(range(len(pts)))
            start = int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))
            pathi = [start]; rest.remove(start)
            while rest:
                last = pts[pathi[-1]]
                dd = np.linalg.norm(pts[rest] - last, axis=1)
                j = int(np.argmin(dd))
                if dd[j] > 3.0 * dx:
                    break
                pathi.append(rest.pop(j))
            sp = pts[pathi]
            ax.plot(sp[:, 0], sp[:, 1], sp[:, 2], color=col, lw=2.0, alpha=0.95)
    ax.set_xlim(-L / 2, L / 2); ax.set_ylim(-L / 2, L / 2); ax.set_zlim(-L / 2, L / 2)
    ax.set_title(lab_v, fontsize=10)
    ax.view_init(elev=elev, azim=azim)
    ax.tick_params(labelsize=6)
plt.suptitle("" % len(keep),
             fontsize=13)
plt.tight_layout()
plt.savefig("", dpi=140, bbox_inches="tight")
plt.close()
print("cordas_densidade.png  (%d fios)" % len(keep))

if psi is not None:
    ph = np.angle(psi)

    def winding(a, b, c, d):

        s = 0.0
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            dphi = v - u
            s += (dphi + np.pi) % (2 * np.pi) - np.pi
        return s
    def vortex_points(ph):
        pts = []
        a = ph[:-1, :-1, :]; b = ph[1:, :-1, :]; c = ph[1:, 1:, :]; d = ph[:-1, 1:, :]
        w = ((b - a + np.pi) % (2 * np.pi) - np.pi) + \
            ((c - b + np.pi) % (2 * np.pi) - np.pi) + \
            ((d - c + np.pi) % (2 * np.pi) - np.pi) + \
            ((a - d + np.pi) % (2 * np.pi) - np.pi)
        iz = np.argwhere(np.abs(w) > np.pi)
        for i, j, k in iz:
            pts.append((i + 0.5, j + 0.5, k, np.sign(w[i, j, k]), 2))

        a = ph[:-1, :, :-1]; b = ph[1:, :, :-1]; c = ph[1:, :, 1:]; d = ph[:-1, :, 1:]
        w = ((b - a + np.pi) % (2 * np.pi) - np.pi) + \
            ((c - b + np.pi) % (2 * np.pi) - np.pi) + \
            ((d - c + np.pi) % (2 * np.pi) - np.pi) + \
            ((a - d + np.pi) % (2 * np.pi) - np.pi)
        iy = np.argwhere(np.abs(w) > np.pi)
        for i, j, k in iy:
            pts.append((i + 0.5, j, k + 0.5, np.sign(w[i, j, k]), 1))

        a = ph[:, :-1, :-1]; b = ph[:, 1:, :-1]; c = ph[:, 1:, 1:]; d = ph[:, :-1, 1:]
        w = ((b - a + np.pi) % (2 * np.pi) - np.pi) + \
            ((c - b + np.pi) % (2 * np.pi) - np.pi) + \
            ((d - c + np.pi) % (2 * np.pi) - np.pi) + \
            ((a - d + np.pi) % (2 * np.pi) - np.pi)
        ix = np.argwhere(np.abs(w) > np.pi)
        for i, j, k in ix:
            pts.append((i, j + 0.5, k + 0.5, np.sign(w[i, j, k]), 0))
        return np.array(pts) if pts else np.zeros((0, 5))

    vp = vortex_points(ph)
    print("cordas de fase: %d atravessamentos de plaqueta" % len(vp))
    if len(vp):
        xyz = to_phys(vp[:, :3])
        sgn = vp[:, 3]
        fig = plt.figure(figsize=(15, 6))
        for pi, (elev, azim, lab_v) in enumerate(
            [(25, 45, "diagonal"), (25, -45, "diagonal oposta"), (0, -90, "de frente")], 1
        ):
            ax = fig.add_subplot(1, 3, pi, projection="3d")
            pos = sgn > 0
            ax.scatter(xyz[pos, 0], xyz[pos, 1], xyz[pos, 2], s=4,
                       color="#ee6c4d", alpha=0.6, linewidths=0, label="volta +")
            ax.scatter(xyz[~pos, 0], xyz[~pos, 1], xyz[~pos, 2], s=4,
                       color="#5bc0be", alpha=0.6, linewidths=0, label="volta −")
            ax.set_xlim(-L / 2, L / 2); ax.set_ylim(-L / 2, L / 2)
            ax.set_zlim(-L / 2, L / 2)
            ax.set_title(lab_v, fontsize=10)
            ax.view_init(elev=elev, azim=azim)
            ax.tick_params(labelsize=6)
            if pi == 1:
                ax.legend(fontsize=8, loc="upper left")
        plt.suptitle(
            "" % len(vp),
            fontsize=13)
        plt.tight_layout()
        plt.savefig("bravais_outputs_3d/cordas_fase.png", dpi=140, bbox_inches="tight")
        plt.close()
        print("cordas_fase.png")
else:
    print("(cordas de fase puladas: o npz não tem psi_f — rode o "
          "bravais_puro_3d.py atualizado, que agora salva a fase)")

fft3 = np.fft.fftshift(np.abs(np.fft.fftn(rho)))
power = fft3**2
power[N // 2, N // 2, N // 2] = 0.0
flat = np.argsort(power.ravel())[::-1]
n_notes = 40
seen = set()
notes = []
for fi in flat:
    ijk = np.unravel_index(fi, power.shape)
    kvec = (np.array(ijk) - N // 2) * (2 * np.pi / L)
    key = tuple(np.round(np.abs(kvec), 6)) 
    if key in seen:
        continue
    seen.add(key)
    notes.append((kvec, power[ijk]))
    if len(notes) >= n_notes:
        break

fig = plt.figure(figsize=(13, 11))
ax = fig.add_subplot(111, projection="3d")
pmax = notes[0][1]
s = np.linspace(-L / 2, L / 2, 200)
for ni, (kvec, pw) in enumerate(notes):
    kn = np.linalg.norm(kvec)
    if kn < 1e-9:
        continue
    u = kvec / kn 

    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    w1 = np.cross(u, ref); w1 /= np.linalg.norm(w1)
    amp = 1.8 * (pw / pmax) ** 0.5
    line = np.outer(s, u) + np.outer(amp * np.sin(kn * s), w1)
    inside = np.all(np.abs(line) <= L / 2, axis=1)
    col = cmap_life(0.15 + 0.8 * ni / max(n_notes - 1, 1))
    ax.plot(line[inside, 0], line[inside, 1], line[inside, 2],
            color=col, lw=1.0 + 2.5 * pw / pmax, alpha=0.8)
ax.set_xlim(-L / 2, L / 2); ax.set_ylim(-L / 2, L / 2); ax.set_zlim(-L / 2, L / 2)
ax.set_title(""
             "(" % n_notes)
plt.tight_layout()
plt.savefig("", dpi=150, bbox_inches="tight")
plt.close()
print(")" % len(notes))

print(""
      "")
