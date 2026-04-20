from DataHelper.DDI2013 import DDI2023
from transformers import AutoTokenizer, AutoModel
import torch
from torch.utils.data import Dataset,DataLoader
from Models.ExpModel import ExpModel
from tqdm import tqdm
def Train_Test(seed):

    # 测试集
    test_dataset = DDI2023(csv_file_path=r'./Dataset/test.csv')
    test_loader = DataLoader(dataset=test_dataset,batch_size=1,shuffle=False)

    #
    model = ExpModel(hidden_size=768, num_classes=5).cuda()
    state_dict = torch.load(r'pth path', map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2
    )
    criterion = torch.nn.CrossEntropyLoss()

    # 词句token化
    model_dir = "./pretrained/pubmedbert"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    seq_model = AutoModel.from_pretrained(model_dir).cuda()

    # 记录最佳、最后
    best_AUC = 0.0
    best_AUPR = 0.0
    best_Accuracy = 0.0
    best_Precision = 0.0
    best_Recall = 0.0
    best_F1 = 0.0
    best_epoch = 0
    last_AUC = 0.0
    last_AUPR = 0.0
    last_Accuracy = 0.0
    last_Precision = 0.0
    last_Recall = 0.0
    last_F1 = 0.0

    # 训练开始
    with torch.no_grad():

        # 一次训练
        model.eval()
        train_loss = 0
        for datas in tqdm(test_loader):
            # 准备数据
            drug1 = datas['drug1']
            drug2 = datas['drug2']
            text = datas['text']
            label = datas['label'].long().cuda()

            # 确保都是字符串（string，字符串）
            drug1 = [str(x) for x in drug1]
            drug2 = [str(x) for x in drug2]
            text = [str(x) for x in text]

            # 分别构造两个输入
            # input1: drug1 + text
            # input2: drug2 + text
            input1 = [f"{d1}:{t}" for d1, t in zip(drug1, text)]
            input2 = [f"{d2}:{t}" for d2, t in zip(drug2, text)]

            # 分别编码（encode，编码）
            enc1 = tokenizer(
                input1,
                return_tensors="pt",
                truncation=True,
                padding='max_length',
                max_length=128
            )

            enc2 = tokenizer(
                input2,
                return_tensors="pt",
                truncation=True,
                padding='max_length',
                max_length=128
            )
            # 把 tokenizer 输出整体搬到 GPU
            enc1 = {k: v.cuda() for k, v in enc1.items()}
            enc2 = {k: v.cuda() for k, v in enc2.items()}

            # 前向传播（forward，前向计算）
            with torch.no_grad():
                output1 = seq_model(**enc1)
                output2 = seq_model(**enc2)
                # 取 CLS 向量（embedding，嵌入向量）
                emb1 = output1.last_hidden_state#.cuda()  # [batch_size, L, 768]
                emb2 = output2.last_hidden_state#.cuda()  # [batch_size, L, 768]]
                # print("emb1 shape:", emb1.shape)
                # print("emb2 shape:", emb2.shape)

            pred = model(emb1, emb2)    # [batch_size, num_classes] 且没有经过softmax
            loss = criterion(pred, label)

            # 优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 记录
            train_loss += loss.item()
if __name__ == '__main__':
    seed = 42
    Train_Test(seed)
