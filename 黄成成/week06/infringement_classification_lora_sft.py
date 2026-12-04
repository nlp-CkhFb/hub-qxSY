import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, BertTokenizer, AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig

#==================参数==========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

base_file = os.path.abspath(__file__)
base_path = os.path.dirname(base_file)
train_filename = "data.csv"
text_filename = "text_test-00000-of-00001.parquet"
model_id = "Qwen/Qwen3-0.6B"
base_model_path = ""
max_epochs = 3
lr = 3e-5

lora_config = LoraConfig(
    r=4,                      # 秩，常用 4/8/16
    lora_alpha=8,            # 缩放系数，一般等于2*r
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "v_proj"]
)

class InfringementDataset(Dataset):
    def __init__(self, filename, dataset_type):
        super().__init__()
        self.data = pd.read_csv(filename).to_dict("records")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        size = len(self.data)
        if dataset_type == 1:
            self.data = self.data[:int(size * 0.9)]
        else:
            self.data = self.data[int(size * 0.9):]
        negative = 0
        positive = 0
        for item in self.data:
            if item.get('label') == 1:
                positive += 1
            else:
                negative += 1
        print(f"{'训练' if dataset_type == 1 else '验证'}数据集， 正样本数: {positive}, 负样本数: {negative}")
                        

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        item = self.data[index]
        # text_list = []
        # text_list.append(item["target_content"])
        # text_list.append(item["trademark_name"])
        # text_list.append(item["merchant_name"])
        # text_list.append(item["merchant_industry_category"])
        # text_list.append(item["ecommerce_type"])
        target_content = item.get('target_content', "[UNK]")
        merchant_name = item.get('merchant_name', "[UNK]")
        merchant_industry_category = item.get('merchant_industry_category', "[UNK]")
        trademark_name = item.get('trademark_name', "[UNK]")
        trademark_industry_category = ",".join(item.get('trademark_industry_category', ["UNK"]))

        text_a = f"{target_content} {merchant_name} {merchant_industry_category}"
        text_b = f"{trademark_name} {trademark_industry_category}"
        out = self.tokenizer(text= text_a,
                             text_pair = text_b, 
                             max_length = 128, 
                             truncation=True,
                             padding="max_length",
                             return_tensors= "pt")
        # x = f"<CLS>{item["target_content"]}<SEP>item{item["trademark_name"]}" \
        #     f"<SEP>{item["merchant_name"]}<SEP>{item["merchant_industry_category"]}<SEP>{item["ecommerce_type"]}"
        y = item['label']
        return out["input_ids"].squeeze(0), out["attention_mask"].squeeze(0), torch.tensor(y, dtype=torch.long)



class InfringenmentClassification(nn.Module):
    def __init__(self, model_id, n_dim, n_classify):
        super().__init__()
        model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model = get_peft_model(model, lora_config).to(device)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(n_dim, n_classify)


    def forward(self, x, attention_mask, y= None):
        out = self.bert(input_ids=x, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0] # 取CLS
        cls_emb = self.dropout(cls_emb)
        return self.classifier(cls_emb)

def load_dataset(filename):
    df = pd.DataFrame(filename)
    pass

def train_sft():
    train_dataset = InfringementDataset(os.path.join(base_path, train_filename), 1)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, drop_last=True)
    val_dataset = InfringementDataset(os.path.join(base_path, train_filename), 2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True, drop_last=True)
    model = InfringenmentClassification(model_id, 768, 2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    weight = torch.tensor([1.0, 7.0], dtype=torch.float).to(device)
    for i in range(0, max_epochs):
        # 训练
        model.train()
        loss_sum = torch.tensor(0, dtype=torch.float, device=device)
        batch =1
        for x, m, y in train_loader:
            x = x.to(device)
            m = m.to(device)
            y = y.to(device)
            y_pred = model(x, m)
            loss = F.cross_entropy(y_pred, y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"train, epoch: {i+1}, batch: {batch}, loss: {loss.item():.4f}")
            batch +=1
            pred = torch.argmax(y_pred, dim = -1)
            loss_sum += loss
        print(f"train, epoch: {i+1}, loss: {loss_sum.item()/ len(train_loader) :.4f})")
        

        # 验证
        model.eval()
        with torch.no_grad():
            val_loss_sum = torch.tensor(0, dtype=torch.float, device=device)
            batch =1
            tp = 0
            fp = 0
            tn = 0
            fn = 0
            for x, m, y in val_loader:
                x = x.to(device)
                m = m.to(device)
                y = y.to(device)
                y_pred = model(x, m)
                loss = F.cross_entropy(y_pred, y)
                print(f"validation, epoch: {i+1}, batch: {batch}, loss: {loss.item():.4f}")
                pred = torch.argmax(y_pred, dim = -1)
                tp += ((pred == 1) & (y == 1)).sum().item()
                fp += ((pred == 1) & (y == 0)).sum().item()
                tn += ((pred == 0) & (y == 0)).sum().item()
                fn += ((pred == 0) & (y == 1)).sum().item()
                batch +=1
                val_loss_sum += loss
            print(f"validation, epoch: {i+1}, loss: {val_loss_sum.item()/ len(val_loader) :.4f})")
            total = tp + fp + tn + fn
            acc = (tp + tn) / total if total > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            print(f"epoch: {i+1}, accuaracy: {acc}, recall: {recall}, precision: {precision}, f1: {f1}")
    torch.save(model.state_dict(), "model1117.bin")
    
def predict():
   pass

if __name__ == "__main__":
    # tokenizer = AutoTokenizer.from_pretrained(model_id)
    # # 打印文档字符串
    # print(tokenizer.__doc__)
    # # 或者看call方法（就是tokenizer(xxx)这个调用）
    # print(tokenizer.__call__.__doc__)
    train_sft()


    




 