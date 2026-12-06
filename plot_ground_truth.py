"""
import pandas as pd
import matplotlib.pyplot as plt

file_path = "nclt_dataset/ground_truth/groundtruth_2012-09-28.csv"
data = pd.read_csv(file_path, header=None, skipinitialspace=True)

x = data.iloc[:, 1]
y = data.iloc[:, 2]

plt.figure(figsize=(10, 8))
plt.plot(x, y, label="Ground Truth", linewidth=1.2)
plt.scatter(x.iloc[0], y.iloc[0], color="green", label="Start", zorder=3)
plt.scatter(x.iloc[-1], y.iloc[-1], color="red", label="End", zorder=3)
plt.xlabel("X Position (m)")
plt.ylabel("Y Position (m)")
plt.title("NCLT Ground Truth Trajectory - 2012-09-28")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("ground_truth_trajectory.png", dpi=300)
plt.show()
"""
import matplotlib.pyplot as plt
import pandas as pd

file_path = "nclt_dataset/ground_truth/groundtruth_2012-09-28.csv"
data = pd.read_csv(file_path, header=None, skipinitialspace=True)

x = pd.to_numeric(data.iloc[:, 1], errors="coerce")
y = pd.to_numeric(data.iloc[:, 2], errors="coerce")
mask = x.notna() & y.notna()
x, y = x[mask].to_numpy(), y[mask].to_numpy()

# Choose ONE transform to test:
# 1) 90 deg clockwise:
# x_t, y_t = y, -x
# 2) Flip horizontally then 90 deg clockwise:
# x_fl, y_fl = -x, y
# x_t, y_t = y_fl, -x_fl
# 3) Swap (x, y) -> (y, x):
x_t, y_t = y, x

plt.figure(figsize=(10, 8))
plt.plot(x_t, y_t, linewidth=1.2)
plt.scatter(x_t[0], y_t[0], color="green", label="Start", zorder=3)
plt.scatter(x_t[-1], y_t[-1], color="red", label="End", zorder=3)
plt.xlabel("Transformed X")
plt.ylabel("Transformed Y")
plt.title("Transformed Trajectory")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("transformed_trajectory.png", dpi=300)
plt.show()