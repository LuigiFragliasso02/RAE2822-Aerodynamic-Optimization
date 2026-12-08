import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("history.csv")
df.columns = df.columns.str.strip().str.strip('"')

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

# Residui
for col in df.columns:
    if col.lower().startswith("rms"):
        ax[0, 0].plot(df[col], label=col)

ax[0, 0].set_title("Residual convergence")
ax[0, 0].legend()

# Portanza
ax[0, 1].plot(df["CL"], color="blue")
ax[0, 1].set_title("Lift coefficient")

# Resistenza
ax[1, 0].plot(df["CD"], color="red")
ax[1, 0].set_title("Drag coefficient")

# Efficienza
ax[1, 1].plot(df["CL"] / df["CD"], color="green")
ax[1, 1].set_title("Aerodynamic efficiency CL/CD")

for a in ax.flat:
    a.set_xlabel("Iteration")
    a.grid(True)

plt.tight_layout()
plt.savefig("convergence.png", dpi=300)
plt.show()

print("Final results:")
print("CL =", df["CL"].iloc[-1])
print("CD =", df["CD"].iloc[-1])
print("CL/CD =", df["CL"].iloc[-1] / df["CD"].iloc[-1])