# -*- coding: utf-8 -*-
# @Time    : 2024/4/22 下午3:26
# @Author  : yang chen
import pandas as pd
from torch.utils.data import Dataset,DataLoader

class DDI2023(Dataset):
    def __init__(self,csv_file_path=None):
        # 读取 CSV 文件
        self.df = pd.read_csv(csv_file_path)

        # 可选：重置索引（index 索引）
        self.df = self.df.reset_index(drop=True)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        data = {
            "text": row["text"],
            "drug1": row["drug1"],
            "drug2": row["drug2"],
            "type": row["type"],
            "label": row["label"]
        }

        return data

    def __len__(self):
        return len(self.df)

if __name__=="__main__":
    dataset = DDI2023('../Dataset/test.csv')
    data = dataset[100]
    print(data["text"])
    print(data["drug1"])
    print(data["drug2"])
    print(data["label"])
    print(data["type"])
    print(len(dataset))