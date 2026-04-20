# -*- coding: utf-8 -*-
# @Time    : 2024/4/22 上午10:24
# @Author  : yang chen
import os
import torch
import time

class Config():
    def __init__(self):
        self.project_home = os.getcwd()
        self.project_time_name = str(time.time_ns())
        self.is_CV = False
        self.num_kfold = 5
        self.batch_size = 1024
        self.train_epoch = 100
        self.lr = 1e-4
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.DDI_190819_PATH = os.path.join(self.project_home,'Dataset','DDI_190819')
        self.DATASET = self.DDI_190819_PATH
        self.log_path = os.path.join(self.project_home, 'Log',self.project_time_name)
        self.checkpoint_path = os.path.join(self.project_home, 'CheckPoint' ,self.project_time_name)

        # HuggingFace相关
        self.ChemBerta_Path = os.path.join(self.project_home,'HuggingFace','ChemBERTa_77M_MLM')
        self.ChemBerta_MaxLen = 128

        # 创建文件夹
        self.check_and_create_dir()

    def check_and_create_dir(self):
        for path in [self.log_path,self.checkpoint_path]:
            if not os.path.exists(path):
                os.makedirs(path)

