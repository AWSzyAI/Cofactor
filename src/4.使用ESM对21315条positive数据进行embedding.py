import pandas as pd
import esm
import torch
from tqdm import tqdm
import pickle
import os
from torch.cuda.amp import autocast

# 检查CUDA是否可用
print(torch.cuda.is_available())  # 检查是否有可用的GPU
print(torch.cuda.current_device())  # 显示当前使用的GPU
print(torch.cuda.get_device_name(torch.cuda.current_device()))  # 获取GPU名称

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 读取数据
df = pd.read_csv('./data/positive_smiles.csv')
# test = df.iloc[:100]
# df = test

# 保存和加载中间结果的函数
def save_checkpoint(sequence_representations, filename='./checkpoint.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(sequence_representations, f)
    print(f"Checkpoint saved with {len(sequence_representations)} sequences.")

def load_checkpoint(filename='./checkpoint.pkl'):
    if os.path.exists(filename):
        try:
            with open(filename, 'rb') as f:
                return pickle.load(f)
        except EOFError:
            print("Checkpoint file is incomplete or corrupted. Starting fresh.")
    return []  # 返回空列表，表示从头开始计算

# seq2vectorbyESM2函数：批量处理并保存checkpoint
def seq2vectorbyESM2(df, batch_size=32, checkpoint_filename='./checkpoint.pkl', save_interval=1000):
    # Load ESM-2 model
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model.eval()  # disables dropout for deterministic results
    
    # 将模型迁移到GPU
    model.to(device)

    protein_data = df[['Protein names', 'Sequence']]
    # Initialize an empty list to store sequence representations, and load checkpoint if available
    sequence_representations = load_checkpoint(checkpoint_filename)

    # 计算已处理的部分
    processed_batches = len(sequence_representations) // batch_size

    # Split the data into batches and use tqdm to show progress
    for start_idx in tqdm(range(processed_batches * batch_size, len(protein_data), batch_size), desc="Processing batches", unit="batch"):
        end_idx = min(start_idx + batch_size, len(protein_data))
        batch_data = protein_data[start_idx:end_idx]

        # Convert batch to model input format
        batch_labels, batch_strs, batch_tokens = batch_converter(list(zip(batch_data['Protein names'], batch_data['Sequence'])))
        batch_tokens = batch_tokens.to(device)  # 将输入数据迁移到GPU
        batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

        # 使用混合精度计算来减少内存占用
        with autocast():
            with torch.no_grad():
                results = model(batch_tokens, repr_layers=[33], return_contacts=True)

        # Extract token-level representations (layer 33 is the third-to-last layer)
        token_representations = results["representations"][33]

        # Aggregate the token representations for each sequence: average across tokens
        for i, tokens_len in enumerate(batch_lens):
            sequence_representations.append(token_representations[i, 1 : tokens_len - 1].mean(0))

        # 清理缓存
        torch.cuda.empty_cache()

        # 每处理`save_interval`条数据保存一次checkpoint
        if len(sequence_representations) % save_interval == 0:
            save_checkpoint(sequence_representations, checkpoint_filename)

    return sequence_representations

# Example usage
sequence_in_1280_vector = seq2vectorbyESM2(df, batch_size=1, checkpoint_filename='./checkpoint.pkl', save_interval=100)
print(len(sequence_in_1280_vector), len(sequence_in_1280_vector[0]))

# save sequence_representations
save_checkpoint(sequence_in_1280_vector, './output/sequences_embeddings.pkl')

# RuntimeError: [enforce fail at alloc_cpu.cpp:66] . DefaultCPUAllocator: can't allocate memory: you tried to allocate 103785292800 bytes. Error code 12 (Cannot allocate memory)
# 当前节点 infinity节点
# %Cpu(s):  1.1 us,  0.1 sy,  0.0 ni, 97.3 id,  1.4 wa,  0.0 hi,  0.0 si,  0.0 st
# MiB Mem : 128239.2 total, 101395.1 free,  18549.5 used,   8294.6 buff/cache
# MiB Swap:   4096.0 total,    136.9 free,   3959.1 used. 107219.4 avail Mem 
# node01节点：
# %Cpu(s): 87.5 us,  5.7 sy,  0.0 ni,  6.2 id,  0.0 wa,  0.6 hi,  0.0 si,  0.0 st
# MiB Mem : 257241.7 total, 179303.1 free,  10675.4 used,  67263.2 buff/cache
# MiB Swap:   4096.0 total,   4096.0 free,      0.0 used. 242581.2 avail Mem 

# 故事是这样的，继我昨天到今早用了782m 31.4s把数据中每个Cofactor都查询到了对应的SMILES后，
# 我企图使用1张4090对21315个Cofactor数据not null的Enzyme的Sequence数据通过ESM2模型进行embedding
# 默认batch size=32时直接无法计算，一路调到1才能跑起来。但要算32h，一看为什么，因为没卡。
# ssh切换到node01，node01在内网，没法用vscode直接连上，只能先连infinty然后切换到node01，
# 给我憋屈一早上。实在没办法.ipynb降尊为.py开始跑，一通优化，只要算3h。

# 早上十点，开算。算到下午2点，还剩3h。我受不了了，开始找生科的师兄要卡。师兄不给。
# 不给就不给吧，我找计电院呼叫支援，一通联系，找大模型课题组要来了8张A40，美滋滋开始并行计算。
# 一共8张，我谦虚一点，只用4张。一通操作，调用2，3，4，5号。呕吼，

# RuntimeError: module must have its parameters and buffers on device cuda:2 
# (device_ids[0]) but found one of them on device: cuda:0
# 这个错误表明 DataParallel 需要确保所有模型参数和缓冲区都位于主设备（在您的情况下是 cuda:2）。
# 但是，模型在某些设备上仍然包含参数，因此会抛出该错误。
# 好好好，device_ids = [2,3, 4, 5]，model.to(device_ids[0]) 
# 能跑了，但是贼慢，我原来一张卡3h，现在四张卡6小时，大部分时间利用率是0，偶尔蹦一下66%
# 史前显卡尚未被我驯服。行吧多卡不好用我就用一张卡呗，

# batch_size=4 1张A40 呕吼，爆显存
# torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 8.51 GiB. GPU 

# batch_size=2 1张A40 ,显存足够但是速度很慢，哟啊五个小时，还不如4090
# 17242MiB / 46068MiB |     98%  00:54<5:26:50, 

# 关键是每次算到3700 条后就算不动了，一定会爆显存
# 我觉得关键在于load_checkpoint()不应该加载所有的数据，应该加载最后一次保存的数据
# 然后接着算，每次新算的内容存在结果文件里，这样就不会爆显存了
# 使用checkpoint.csv记录已经处理的数据的索引
# 每次处理{save_interval}的数据后，增量地保存在sequence_in_1280_vector.csv中
# (sequence_in_1280_vector适合存在csv中吗？他是一个1280维度的向量，更好的方法是什么？)//
# 改成h5

# 绷不住了，最后还是用一张4090， batch_size=1老实算吧
# 改成每100条数据存一下之后突然快了不少，貌似只要30分钟就能算完了。
# 让我看看你的效果
