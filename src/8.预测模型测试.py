import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import transformers
import tqdm
from tqdm import tqdm
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from transformers import BertModel, BertTokenizer
import pickle
import torch
import os
import pandas as pd
def load_checkpoint(filename='./sequences_embeddings.pkl'):
    if os.path.exists(filename):
        try:
            with open(filename, 'rb') as f:
                # 加载数据
                sequence_representations = pickle.load(f)
            
            # 检查是否包含 CUDA 张量，并将其迁移到 CPU
            if isinstance(sequence_representations, list):
                # 遍历并将所有 CUDA 张量迁移到 CPU
                sequence_representations = [rep.cpu() if rep.is_cuda else rep for rep in sequence_representations]
            
            return sequence_representations

        except EOFError:
            print("Checkpoint file is incomplete or corrupted. Starting fresh.")
    return []  # 返回空列表，表示从头开始计算

# 加载已保存的表示数据
loaded_sequence_representations = load_checkpoint('./output/sequences_embeddings.pkl')
print(f"Loaded {len(loaded_sequence_representations)} sequences from checkpoint.")
# Loaded 21315 sequences from checkpoint.

df = pd.read_csv('./data/positive_smiles.csv')
print(f"第一条数据为：{df.iloc[0]}\nSequence的ESM嵌入的结果为：\
    {loaded_sequence_representations[0]}\n\
    一共有{len(loaded_sequence_representations)}=={df.shape[0]}条数据")

# 第一条数据为：Protein names         Ochratoxinase (OTase) (EC 3.4.17.-) (Amidohydr...
# Organism                                              Aspergillus niger
# Length                                                              480
# Sequence              MVRRIASATPMVQSPMSPLGTTYCVRPNPVSLNLQRRPLVIASTDE...
# EC number                                                      3.4.17.-
# Catalytic activity    CATALYTIC ACTIVITY: Reaction=H2O + ochratoxin ...
# Cofactor              COFACTOR: Name=Zn(2+); Xref=ChEBI:CHEBI:29105;...
# EC_class                                                              3
# Cofactor_names                                               ['Zn(2+)']
# Cofactor_CHEBI_ID                                             ['29105']
# Cofactor_SMILES                                              ['[Zn++]']
# Name: 0, dtype: object
# Sequence的ESM嵌入的结果为：    tensor([ 0.0369, -0.0151,  0.0266,  ..., -0.1617,  0.0500,  0.0772])
#     一共有21315==21315条数据
# 1. 读取数据
print("Loading data...")

# sequence_embeddings = torch.load('./output/sequences_embeddings.pkl')
sequence_embeddings = loaded_sequence_representations
cofactor_labels = df['Cofactor_CHEBI_ID'].apply(lambda x: eval(x) if isinstance(x, str) else x)
cofactor_labels = cofactor_labels.apply(lambda x: x[0] if len(x) > 0 else 'UNKNOWN')

# 2. 标签编码 & 处理不平衡
print("Encoding labels and balancing dataset...")
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(cofactor_labels)

print(np.unique(y, return_counts=True))
# (array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
#        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
#        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
#        51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
#        68]), array([   2,  765,    2,   29, 9734,  177,    2,    1,    1,  379,  192,
#          60,  257,    1,    5,  743,   20,  493,  116,  123, 2212,  552,
#           2,  494,    5,    1,    1,    9,    4,    5,  188,    1,    4,
#           2,   20, 1439,   98,   12,    1,  847,   16,    2,    8,  142,
#           5,   10,   82,  623,    1,    4,  845,    2,    4,  460,    1,
#           1,    1,    2,    2,    3,   36,   21,    1,    7,    4,    1,
#           1,   13,   18]))


X = torch.stack(sequence_embeddings).numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X)
print(X.shape, y.shape)
print(y)

# 降低 k_neighbors / 删除极少样本的类别 / 使用 BorderlineSMOTE 或 ADASYN

# 方案1：删除只有1个样本的类，使用SMOTE，设置k_neighbors=1
# label_counts = pd.Series(y).value_counts()
# valid_labels = label_counts[label_counts > 2].index
# mask = np.isin(y, valid_labels)
# X_filtered, y_filtered = X[mask], y[mask]
# smote = SMOTE(random_state=42, k_neighbors=1)
# X_resampled, y_resampled = smote.fit_resample(X, y)

from imblearn.over_sampling import BorderlineSMOTE, ADASYN
label_counts = pd.Series(y).value_counts()
valid_labels = label_counts[label_counts > 5].index
mask = np.isin(y, valid_labels)
X_filtered, y_filtered = X[mask], y[mask]
# 尝试 Borderline-SMOTE
smote = BorderlineSMOTE(random_state=42, k_neighbors=5)
X_resampled, y_resampled = smote.fit_resample(X, y)

# # 尝试 ADASYN
# adasyn = ADASYN(random_state=42, n_neighbors=2)
# X_resampled, y_resampled = adasyn.fit_resample(X, y)


# 某些类别的样本数量过少（如只有1-2条数据），导致 SMOTE 试图生成新样本时，无法找到足够的邻居（默认 k_neighbors=5）
# Traceback (most recent call last):
#   File "/public/home/hzh/szy/Cofactor/src/8.预测模型测试.py", line 76, in <module>
#     X_resampled, y_resampled = smote.fit_resample(X, y)
#   File "/public/home/hzh/.local/lib/python3.10/site-packages/imblearn/base.py", line 202, in fit_resample
#     return super().fit_resample(X, y, **params)
#   File "/public/home/hzh/.local/lib/python3.10/site-packages/sklearn/base.py", line 1389, in wrapper
#     return fit_method(estimator, *args, **kwargs)
#   File "/public/home/hzh/.local/lib/python3.10/site-packages/imblearn/base.py", line 105, in fit_resample
#     output = self._fit_resample(X, y, **params)
#   File "/public/home/hzh/.local/lib/python3.10/site-packages/imblearn/over_sampling/_smote/base.py", line 359, in _fit_resample
#     nns = self.nn_k_.kneighbors(X_class, return_distance=False)[:, 1:]
#   File "/public/home/hzh/.local/lib/python3.10/site-packages/sklearn/neighbors/_base.py", line 853, in kneighbors
#     raise ValueError(
# ValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 2, n_samples = 2

# 3. 划分训练 & 测试集
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42)

# 4. 机器学习模型列表
ml_models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(probability=True),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss'),
    "LightGBM": LGBMClassifier(),
    "CatBoost": CatBoostClassifier(verbose=0)
}

# 5. 训练 & 评估 机器学习模型
results = {}
print("Training traditional ML models...")
for name, model in tqdm(ml_models.items()):
    start = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
    results[name] = (acc, f1, auc, time.time() - start)

# 6. 深度学习模型（MLP）
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

print("Training MLP model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mlp_model = MLP(1280, len(label_encoder.classes_)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(mlp_model.parameters(), lr=0.001)

torch_X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
torch_y_train = torch.tensor(y_train, dtype=torch.long).to(device)
torch_X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
torch_y_test = torch.tensor(y_test, dtype=torch.long).to(device)

mlp_model.train()
start = time.time()
for epoch in tqdm(range(10)):
    optimizer.zero_grad()
    output = mlp_model(torch_X_train)
    loss = criterion(output, torch_y_train)
    loss.backward()
    optimizer.step()

mlp_model.eval()
with torch.no_grad():
    y_pred = torch.argmax(mlp_model(torch_X_test), dim=1).cpu().numpy()
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    results['MLP'] = (acc, f1, 0.0, time.time() - start)

# 7. 预训练模型（ESM-1b）
print("Evaluating ESM-1b model...")
model_name = "facebook/esm-1b"
model = BertModel.from_pretrained(model_name).to(device)
tokenizer = BertTokenizer.from_pretrained(model_name)

def esm_predict(texts):
    tokens = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        embeddings = model(**tokens).last_hidden_state[:, 0, :].cpu().numpy()
    return embeddings

X_train_esm = esm_predict(df['Sequence'].tolist())
X_train_esm, X_test_esm, _, _ = train_test_split(X_train_esm, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42)

xgb_esm = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
start = time.time()
xgb_esm.fit(X_train_esm, y_train)
y_pred_esm = xgb_esm.predict(X_test_esm)
acc_esm = accuracy_score(y_test, y_pred_esm)
f1_esm = f1_score(y_test, y_pred_esm, average='macro')
results['ESM-1b'] = (acc_esm, f1_esm, 0.0, time.time() - start)

# 8. 输出所有结果
print("Final results:")
for name, (acc, f1, auc, t) in results.items():
    print(f"{name}: Accuracy={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}, Time={t:.2f}s")
