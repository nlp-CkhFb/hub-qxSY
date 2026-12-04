from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import os
import torch
import pandas as pd

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

#================= 参数 =====================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
train_filename = "data.csv"
base_file = os.path.abspath(__file__)
base_path = os.path.dirname(base_file)
model_id = "Qwen/Qwen3-0.6B"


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
        target_content = item.get('target_content', "[UNK]")
        merchant_name = item.get('merchant_name', "[UNK]")
        merchant_industry_category = item.get('merchant_industry_category', "[UNK]")
        trademark_name = item.get('trademark_name', "[UNK]")
        trademark_industry_category = ",".join(item.get('trademark_industry_category', ["UNK"]))

        text_a = f"商户信息：{target_content}，店铺名称：{merchant_name}，行业：{merchant_industry_category}"
        text_b = f"商标信息：{trademark_name}，行业： {trademark_industry_category}"

        x = text_a + text_b
        y = item['label']
        return x, y, index

def evaluate():
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto"
    )
    val_dataset = InfringementDataset(os.path.join(base_path, train_filename), 2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True, drop_last=True)
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for x, y, i in val_dataset:
        system_prompt = "你是商标侵权审核专家，只输出1或者0，1表示侵权，0表示不侵权"
        system_prompt = """你是商标侵权审核专家，只输出1或者0，1表示侵权，0表示不侵权。
                        下面是示例：
                        【示例1】
                        商户信息：得知物流，店铺名称：音手哩品司实挑（中山）有限公司，行业：交通运输、仓储和邮政业
                        商标信息：徳知物流，行业：邮政业
                        输出：1
                        原因：文本[得知物流]使用了与品牌[徳知物流]相同或者相似，或者容易造成混淆的表述。	考虑文本[得知物流]，判断注册信息与品牌[徳知物流]提供的服务或商品所属的行业类目相同。	商户名称[音手哩品司实挑（中山）有限公司]与品牌[徳知物流]无信息关联。

                        【示例2】
                        商户信息：利粮液，店铺名称：抖港姬港款三额满有限公司，行业：[UNK]
                        商标信息：利粮液，行业：租赁和商务服务业
                        输出：0
                        原因：考虑文本[利粮液]和注册名称[酒小票]，判断注册信息对品牌[利粮液]提供服务或者存在经营销售行为，属于合理使用场景。

                        请严格遵守：只输出数字1或者0，不要输出别的文字、解释。
                        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": x}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False, # Switches between thinking and non-thinking modes. Default is True.
            do_sample=False
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # conduct text completion
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=32768
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
        print(f"index: {i}, y_pred: {content}, y : {y}")
        if content == "1" and y == 1:
            tp += 1
        elif content == "1" and y ==0:
            fp +=1
        elif content == "0" and y == 0:
            tn +=1
        elif content == "0" and y == 1:
            fn +=1
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"accuaracy: {acc}, recall: {recall}, precision: {precision}, f1: {f1}")  
    

if __name__ == "__main__":
    evaluate()