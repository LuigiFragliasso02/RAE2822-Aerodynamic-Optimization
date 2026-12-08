from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
source = folder / "RAE2822_NASA.dat"

lines = source.read_text(encoding="utf-8-sig").splitlines()
header_index = next(
    (
        i
        for i, line in enumerate(lines)
        if all(label in line.lower() for label in ("x/c", "lower", "upper"))
    ),
    None,
)
if header_index is None:
    raise ValueError(f"Intestazione della tabella NASA non trovata in {source.name}")

data = np.loadtxt(lines[header_index + 1 :], ndmin=2)
x = data[:, 0]
y_lower = -data[:, 1]
y_upper = data[:, 2]

upper = np.column_stack((x, y_upper))
lower = np.column_stack((x, y_lower))
coordinates = np.vstack((upper[::-1], lower[1:]))

np.savetxt(
    folder / "RAE2822.dat",
    coordinates,
    fmt="%.8f",
    header="RAE2822",
    comments="",
)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(coordinates[:, 0], coordinates[:, 1], "b.-")
ax.set(xlabel="x/c", ylabel="y/c", title="RAE2822 - Coordinate NASA")
ax.set_aspect("equal")
ax.grid(True)
fig.tight_layout()
fig.savefig(folder / "geometry.png", dpi=200)
plt.close(fig)

print("File RAE2822.dat creato")
print("Numero di punti:", len(coordinates))