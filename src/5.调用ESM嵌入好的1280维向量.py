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

df = pd.read_csv('./data/positive_smiles.csv')
print(f"第一条数据为：{df.iloc[0]}\nSequence的ESM嵌入的结果为：\
    {loaded_sequence_representations[0]}\n\
    一共有{len(loaded_sequence_representations)}=={df.shape[0]}条数据")
# loaded_sequence_representations[i]
# print(loaded_sequence_representations[:3])

# (esm) [hzh@node01 Cofactor]$ python 4-1.py
# Loaded 21315 sequences from checkpoint.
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

# 下面我打算使用对比学习来实现针对未知酶序列的Cofactor预测。对于目前每条酶数据的1280维向量，
# 通过对比学习使得其拥有相同Cofactor的向量距离尽可能小，拥有不同Cofactor的向量距离尽可能远。
# 此外，考虑到一条序列可能会有多个Cofactor，那么这条数据应该到每种Cofactor簇中心的总距离尽可
# 能小。

# 涉及到的数据有
# loaded_sequence_representations: 1280维向量，21315条数据
# df['Cofactor_CHEBI_ID ']: 每条酶的对应CoFactor的CHEBI_ID列表，21315条数据，例如：['18420', '29035', '29108']

# train test split: 80% train, 20% test



# 参考CLEAN的思路
# During training, positives and negatives were sampled on the basis of df['Cofactor_CHEBI_ID ']. 
# The input sequences were embedded and passed through a neural network. The series of
# squares with warm colors stands for the rep resentation of input sequence embedded
# by ESM-1b. Similarly, the sequence embeddings obtained from the supervised
# contrastive learning neural network are illustrated by cool colors

# Unlike previously developed ML algorithms
# that frame EC number prediction tasks as a
# multilabel classification problem, CLEAN used
# a contrastive learning (16, 17) framework.

# 参考CLEAN的代码




def train(model, args, epoch, train_loader,
          optimizer, device, dtype, criterion):
    model.train()
    total_loss = 0.
    start_time = time.time()

    for batch, data in enumerate(train_loader):
        optimizer.zero_grad()
        anchor, positive, negative = data
        anchor_out = model(anchor.to(device=device, dtype=dtype))
        positive_out = model(positive.to(device=device, dtype=dtype))
        negative_out = model(negative.to(device=device, dtype=dtype))

        loss = criterion(anchor_out, positive_out, negative_out)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if args.verbose:
            lr = args.learning_rate
            ms_per_batch = (time.time() - start_time) * 1000
            cur_loss = total_loss 
            print(f'| epoch {epoch:3d} | {batch:5d}/{len(train_loader):5d} batches | '
                  f'lr {lr:02.4f} | ms/batch {ms_per_batch:6.4f} | '
                  f'loss {cur_loss:5.2f}')
            start_time = time.time()
    # record running average training loss
    return total_loss/(batch + 1)

# 基于Cofactor的SMIELS，使用SMILES-Transformer来改进一下Embedding，将分类任务改为翻译/生成任务，然后
# 根据相似度？来预测Cofactor。
# 我们的工作和CLEAN的区别在于,CLEAN通过向量化酶的序列来通过对比学习来预测EC number,我们通过向量化酶序列来通过对比学习预测Cofactor


# 簇内相似性最大，簇间相似性最小。