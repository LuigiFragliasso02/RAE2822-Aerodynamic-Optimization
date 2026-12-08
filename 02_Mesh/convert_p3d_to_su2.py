from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent

TOL = 1e-8

# =====================================================
# 1. LETTURA PLOT3D ASCII 2D
# =====================================================

with open(folder / "RAE2822.p3d") as f:
    ni, nj = map(int, f.readline().split())

    values = np.fromstring(
        f.read().replace("D", "E").replace("d", "e"),
        sep=" "
    )

n = ni * nj

if ni < 4 or nj < 2 or values.size != 2 * n:
    raise ValueError("Formato Plot3D 2D non previsto")

x = values[:n].reshape(nj, ni)
y = values[n:].reshape(nj, ni)

xy = np.stack((x, y), axis=-1)

if not np.isfinite(xy).all():
    raise ValueError("Coordinate non valide")


# =====================================================
# 2. CHIUSURA PERIODICA DELLA O-GRID
# =====================================================

# La prima e l'ultima colonna devono coincidere
# lungo tutta la direzione radiale.

seam_error = np.linalg.norm(
    xy[:, 0] - xy[:, -1],
    axis=1
)

print(f"Dimensioni Plot3D: {ni} x {nj}")
print(f"Errore massimo di chiusura: {seam_error.max():.3e}")

if np.any(seam_error > TOL):
    raise ValueError(
        "O-grid non chiusa: controllare il file Plot3D e la topologia"
    )

# Rimozione dei nodi duplicati

points = xy[:, :-1, :].reshape(-1, 2)

ids = np.arange(
    nj * (ni - 1)
).reshape(nj, ni - 1)

# Prima e ultima colonna condividono gli stessi ID

ids = np.column_stack((ids, ids[:, 0]))


# =====================================================
# 3. CREAZIONE DELLE CELLE QUADRILATERE
# =====================================================

cells = []

for j in range(nj - 1):
    for i in range(ni - 1):

        q = [
            ids[j, i],
            ids[j, i + 1],
            ids[j + 1, i + 1],
            ids[j + 1, i]
        ]

        cells.append(q)

cells = np.asarray(cells, dtype=int)


# =====================================================
# 4. CONTROLLO DELLE AREE E DELL'ORIENTAMENTO
# =====================================================

p = points[cells]
p = p - p[:, :1, :]

areas = 0.5 * np.sum(
    p[:, :, 0] * np.roll(p[:, :, 1], -1, axis=1)
    - p[:, :, 1] * np.roll(p[:, :, 0], -1, axis=1),
    axis=1
)

# Se tutte le celle hanno orientamento orario,
# invertiamo globalmente la connettivita'.

if np.all(areas < 0):
    cells = cells[:, [0, 3, 2, 1]]
    areas = -areas

if not np.all(np.isfinite(areas) & (areas > 0)):
    raise ValueError(
        "Celle invertite o degeneri: controllare la mesh"
    )


# =====================================================
# 5. DEFINIZIONE DEI MARKER
# =====================================================

# Contorno interno: superficie del profilo

airfoil = [
    (ids[0, i], ids[0, i + 1])
    for i in range(ni - 1)
]

# Contorno esterno: farfield

farfield = [
    (ids[-1, i], ids[-1, i + 1])
    for i in range(ni - 1)
]


# =====================================================
# 6. CONTROLLO TOPOLOGICO DEI BORDI
# =====================================================

edges = Counter()
directed = {}

for q in cells:

    for a, b in zip(q, np.roll(q, -1)):

        key = tuple(sorted((a, b)))

        edges[key] += 1
        directed[key] = (a, b)

if max(edges.values()) != 2:
    raise ValueError("Connettivita' delle celle non valida")

boundary = {
    e for e, count in edges.items()
    if count == 1
}

marker_list = [
    tuple(sorted(e))
    for e in airfoil + farfield
]

if (
    boundary != set(marker_list)
    or len(marker_list) != len(set(marker_list))
):
    raise ValueError(
        "Marker non coerenti con il contorno della mesh"
    )

# Orientamento coerente dei marker

airfoil = [
    directed[tuple(sorted(e))]
    for e in airfoil
]

farfield = [
    directed[tuple(sorted(e))]
    for e in farfield
]


# =====================================================
# 7. SCRITTURA DEL FILE SU2
# =====================================================

with open(folder / "RAE2822.su2", "w") as f:

    f.write("NDIME= 2\n")
    f.write(f"NELEM= {len(cells)}\n")

    # Celle quadrilatere: codice SU2/VTK = 9

    for i, q in enumerate(cells):

        f.write(
            "9 " + " ".join(map(str, q)) + f" {i}\n"
        )

    # Coordinate dei nodi

    f.write(f"NPOIN= {len(points)}\n")

    for i, (px, py) in enumerate(points):

        f.write(f"{px:.12e} {py:.12e} {i}\n")

    # Condizioni al contorno

    f.write("NMARK= 2\n")

    for name, marker in [
        ("AIRFOIL", airfoil),
        ("FARFIELD", farfield)
    ]:

        f.write(f"MARKER_TAG= {name}\n")
        f.write(f"MARKER_ELEMS= {len(marker)}\n")

        for a, b in marker:

            f.write(f"3 {a} {b}\n")


# =====================================================
# 8. VISUALIZZAZIONE DELLA MESH
# =====================================================

fig, ax = plt.subplots(figsize=(12, 8))

ax.plot(x, y, color="black", linewidth=0.25)

ax.plot(x.T, y.T, color="black", linewidth=0.25)

ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("x/c")
ax.set_ylabel("y/c")
ax.set_title("RAE2822 - O-grid")

fig.tight_layout()

# Dominio completo

fig.savefig(
    folder / "mesh_full.png",
    dpi=200
)

# Raffinamento vicino al profilo

ax.set_xlim(-0.15, 1.25)
ax.set_ylim(-0.3, 0.3)

fig.savefig(
    folder / "mesh_zoom.png",
    dpi=200
)

plt.close(fig)


# =====================================================
# 9. RIEPILOGO DELLA CONVERSIONE
# =====================================================

print("Conversione O-grid completata")
print("Nodi:", len(points))
print("Celle:", len(cells))
print("Area minima:", areas.min())
print("Elementi AIRFOIL:", len(airfoil))
print("Elementi FARFIELD:", len(farfield))