import pandas as pd
import matplotlib.pyplot as plt

# CSV 文件路径
csv_path = r"G:\ev_soh_est\project\code\outputs_data1\test_predictions_by_vehicle\Vehicle 15.csv"

# 读取数据
df = pd.read_csv(csv_path)

# 横轴：样本序号
x = df["sample_index"]

# 真实 SOH 和预测 SOH
# 如果你想用原始真实 SOH，把 smooth_soh 改成 raw_soh 即可
true_soh = df["smooth_soh"]
pred_soh = df["pred_soh"]

# 设置图片比例为 5:4
plt.figure(figsize=(5, 4), dpi=300)

# 绘制曲线
plt.plot(x, true_soh, label="True SOH", linewidth=2.0, color="#1f77b4")
plt.plot(x, pred_soh, label="Predicted SOH", linewidth=2.0, color="#d62728", linestyle="--")

# 不添加标题、横纵轴说明
plt.legend(frameon=False, fontsize=9)

# 可选：让图更干净
plt.grid(False)
plt.tight_layout()

# 保存为透明背景 PNG
save_path = r"G:\ev_soh_est\project\code\outputs_data1\Vehicle_15_SOH_curve.png"
plt.savefig(save_path, transparent=True, bbox_inches="tight", pad_inches=0.02)

plt.show()
