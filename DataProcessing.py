import pandas as pd

# 读取Excel
df = pd.read_csv("./Dataset/test_smiles_pos.csv")

# 1️⃣ 筛选 ddi == True
# df_filtered = df[df["ddi"] == True]
df_filtered = df

# 2️⃣ 只保留需要的列
df_filtered = df_filtered[["text", "drug1", "drug2", "type", "label"]]

# 3️⃣ 对 drug1 和 drug2 去重
# 方法：将 drug1 和 drug2 组合排序，避免 A-B 和 B-A 被当成不同
df_filtered["pair"] = df_filtered.apply(
    lambda x: tuple(sorted([x["drug1"], x["drug2"]])), axis=1
)

df_filtered = df_filtered.drop_duplicates(subset="pair")

# 删除辅助列
df_filtered = df_filtered.drop(columns=["pair"])

# 保存结果
df_filtered.to_csv("filtered_output.csv", index=False)