# 模型与训练代码说明（my_model/）

这份文件解释 `my_model/` 里三个文件的每个函数在做什么，以及用到的概念在课件或作业里的出处。

- 页码都是 **PDF 页码**，也就是阅读器里显示的页数，不是幻灯片角落印的编号。
- 行号对应目前的代码版本。代码改动后，行号可能会变。

---

## 0. 整体流程

```
CSV（只有 url 一列）
  │
  ▼  preprocess.py: prepare_data()
标题文字，例如 "best gaming mouse"（只留标题，删掉含数字的词）
  │
  ▼  model.py: texts_to_bucket_ids() → bucket_ids_to_counts()
词袋向量：长度 50,000，第 j 个位置 = 落进第 j 个哈希桶的词的个数
  │
  ▼  model.py: NewsClassifier（logistic regression = 一个 nn.Linear）
两个分数（logits）→ softmax → 概率 → 取较大的一类
  │
  ▼
"FoxNews" 或 "NBC"
```

**提交到排行榜的三个文件**：`my_model/model.py`、`my_model/preprocess.py`、`my_model/model.pt`。

**怎么训练**（在 `my_model` 文件夹里运行，CPU 上大约 10–15 分钟）：

```powershell
python train_baseline.py
```

训练会读上一层的 `url_train.csv` 和 `extra_train.csv`，输出 `model.pt` 和 `results/` 里的表格和图。

**注意**：`train_baseline.py` 会优先使用**上一层**（项目根目录）的 `preprocess.py`。现在它和 `my_model/preprocess.py` 内容一致；以后只改其中一份的话，训练和提交就会对不上。

**测试数据的格式**（Ed post #187）：排行榜给的链接只有 `/some-headline`，网站名和栏目都被删掉，**所有含数字的词也被删掉**。所以模型只能根据标题里的词来判断。

---

## 1. preprocess.py

| 函数 | 行号 | 做什么 | 出处 |
|---|---|---|---|
| `_link_to_text(path)` | L10–29 | 取路径最后一段（标题），还原 `%xx` 和 `&amp;` 这类编码，按 `-` 切词，**删掉含数字的整个词**，再用空格连起来。例：`/select/shopping/best-gaming-mouse-ncna1294260` → `best gaming mouse` | 测试格式：Ed post #187；清洗建议：Project_Intro 第 16 页 4.3.1 节；词袋前的预处理：L20 第 7 页 |
| `_label_from_host(netloc)` | L33–39 | 网站名含 `foxnews` → `"FoxNews"`，含 `nbc` → `"NBC"`，否则 `""`。排行榜链接没有网站名，标签为空 | 课程 baseline 原代码 |
| `_process(url, texts, labels)` | L43–49 | 处理一行：得到标签和文字，加进两个列表。**不跳过任何一行** | 每行必须对应一个输入：Project_Intro 第 7 页 2.3 节 |
| `prepare_data(csv_path)` | L51–83 | 对外入口：读 CSV（有没有 `url` 表头都能读），返回 `(texts, labels)` | 接口规定：Project_Intro 第 8 页 2.3.2 节 |

---

## 2. model.py

### 常量

| 名字 | 行号 | 含义 |
|---|---|---|
| `CLASS_NAMES` | L16 | `["FoxNews", "NBC"]`：类别 0 = FoxNews，1 = NBC，全部代码都按这个顺序 |
| `NUM_BUCKETS` | L18 | 50,000：哈希桶的个数，也就是词袋向量的长度，和 baseline 一样 |

### 函数

| 函数 | 行号 | 做什么 | 出处 |
|---|---|---|---|
| `_simple_tokenize(text)` | L21–26 | 分词：转小写，非字母数字的字符换成空格，按空格切开 | 课程 baseline（`tested baseline/model.py`） |
| `_hash_token(token, mod)` | L29–32 | 用 md5 把一个词变成 0–49,999 之间的桶号。md5 每次结果都一样，训练和预测时能对得上；Python 自带的 `hash()` 每次启动都会变 | 课程 baseline |
| `texts_to_bucket_ids(texts)` | L35–54 | 每段文字 → 每个词的桶号列表。不需要保存词表，模型就只有张量，能直接存进 `model.pt` | 课程 baseline 的哈希方法 |
| `bucket_ids_to_counts(id_lists)` | L57–75 | 桶号列表 → 词袋计数向量，形状 (N, 50000)，`[i, j]` = 第 i 段文字里落进第 j 个桶的词有几个 | 词袋特征：L20 第 5–6 页；文本的特征映射：L02 第 63 页 |
| `texts_to_counts(texts)` | L78–81 | 把上面两步合在一起：文字 → 计数向量 | — |
| `get_model()` | L190–191 | 返回一个 `NewsClassifier()`，是项目规定的入口之一 | Project_Intro 第 8 页 2.3.2 节 |

### `NewsClassifier`（L136–187）：提交的模型

就是 **logistic regression**：

$$p(\text{class} \mid x) = \text{softmax}(Wx + b)$$

其中 x 是标题的词袋计数向量，W 的形状是 2 × 50,000。

| 方法 | 做什么 | 出处 |
|---|---|---|
| `__init__` | 只有一层 `nn.Linear(50000, 2)`，参数就是 W 和 b | logistic 模型：L07 第 13 页；PyTorch 写法：L10 第 29 页 |
| `forward(counts)` | 返回两个类的分数（logits），不是概率。训练时 `F.cross_entropy` 会自己做 softmax | L10 第 29 页（"forward returns scores (logits)"） |
| `lr_probs(counts)` | 对 logits 做 softmax，得到概率 | softmax：L08 第 7 页；预测时取 softmax：L10 第 31 页 |
| `predict(texts)` | 排行榜调用：`eval()` → 计数向量 → 概率 → 取较大的类 → 返回 `"FoxNews"` / `"NBC"` 字符串 | `model.eval()` + `no_grad`：L10 第 31 页；直接返回字符串，可以避免标签映射出错（Ed post #187 第 2 问） |

**为什么只用 logistic regression**：我们在只有标题的数据上比较了课上的几种方法（同一划分，按验证集选超参数）：

| 方法 | 测试集准确率 |
|---|---|
| LR，词频（最终选用） | ~86% |
| LR，TF-IDF | 84.5% |
| MLP，一个隐藏层 | 84.9% |
| 1D CNN | 84.0% |
| 剪枝决策树 | 79.9% |
| kNN | 76.4% |

LR 最好，也最简单、最好解释。决策树需要 463 个节点，和 LR 取平均后（83.5%）反而比 LR 单独用（85.9%）更差，所以去掉了。

### `HashedTextClassifier`（L84–133）：课程 baseline 原模型，没有改动

- 结构：`EmbeddingBag(mean)` → `Linear(128,128)` → `ReLU` → `Linear(128,2)`。它把一段文字里所有词的向量取平均，属于"词袋式"的神经网络（L20 第 11 页）。
- **它不是提交的模型**。保留它，是因为 `train_baseline.py` 要用同样的数据重训它，和我们的模型做对比。项目要求报告里的折线图必须包含 baseline（Project_Intro 第 15 页 4.1 节）。

---

## 3. train_baseline.py

### 3.1 课程 baseline 原有的函数（只做了很小的改动）

| 函数 | 行号 | 做什么 | 出处 |
|---|---|---|---|
| `set_seed(seed)` | L41–45 | 固定 random、numpy、torch 的随机种子，让结果可以复现 | 不同超参数用相同的随机初始化：L11 第 29 页 |
| `_simple_tokenize`、`_hash_token` | L48–57 | 和 `model.py` 里的完全一样（baseline 原本就复制了一份）。**两份必须保持一致** | 课程 baseline |
| `texts_to_bag_inputs(texts, num_buckets)` | L60–77 | 把一批文字变成 `EmbeddingBag` 要的输入：所有词号拼成一条，再用 `offsets` 标出每段从哪里开始。只给 baseline 网络用 | 课程 baseline |
| `encode_labels(labels)` | L80–87 | 标签字符串 → 数字（按字母排序，FoxNews=0，NBC=1） | 课程 baseline |
| `accuracy_from_logits(logits, targets)` | L90–93 | 算准确率 | 课程 baseline |
| `train(...)` | L96–172 | baseline 的训练循环：打乱 → 分批 → `zero_grad` → 前向 → loss → `backward` → `step`，每个 epoch 结束后在验证集上评估。**我们加了一点**：记录每个 epoch 的 loss 和准确率并返回，用来画图 | 训练循环：L10 第 30 页；mini-batch：L10 第 36 页；Adam：L10 第 42 页 |

### 3.2 我们写的函数

| 函数 | 行号 | 做什么 | 出处 |
|---|---|---|---|
| `compute_metrics(pred_ids, true_ids)` | L179–214 | 算 TP、FN、FP、TN（NBC 为正类），以及 accuracy、两类各自的 precision 和 recall。多数类基线永远只猜一类，另一类的 precision 分母会是 0，这时记为 0 | 混淆矩阵和 accuracy：L08 第 12–14 页；precision/recall：L08 第 23–24 页 |
| `take_items(items, idx)` | L217–222 | 按下标取出列表里的元素（用普通循环写，等价于 `[items[i] for i in idx]`） | — |
| `UrlCountDataset` | L225–254 | PyTorch 的 `Dataset`：第 idx 条数据 = 这条链接的计数向量（和标签）。**用到时才生成计数向量**，不会一次占用 (N, 50000) 那么多内存 | 写法照 hw3_skeleton.ipynb 第 75 个 cell（`STKDataset`）；import 照第 70 个 cell |
| `train_one_epoch(...)` | L257–288 | 把训练集完整过一遍并更新参数，返回平均 loss 和准确率 | hw3_skeleton.ipynb 第 89 个 cell；L10 第 30 页 |
| `evaluate(...)` | L291–319 | 把一个数据集过一遍但**不更新参数**（`eval()` + `no_grad`），返回平均 loss 和准确率 | hw3_skeleton.ipynb 第 89 个 cell；L10 第 31 页 |
| `predict_probs(model, id_lists, which)` | L322–339 | 对一批链接算 LR 的概率，返回 (N, 2) 数组。`which` 参数现在只有 `"lr"` | hw3_skeleton.ipynb 第 92 个 cell；L10 第 31 页 |
| `make_optimizer(model, name, lr, wd)` | L342–363 | 建优化器：**权重加 weight decay，bias 不加**。`"sgd"` 是最终使用的；`"adamw"` 只用于对比实验 | 不正则化 bias：L11 第 17 页；weight decay 的公式：L06 第 21 页；SGD：L10 第 36 页；AdamW：L10 第 42 页；参数分组写法：hw2_skeleton.ipynb 第 50 个 cell |
| `train_logistic_regression(...)` | L366–423 | 训练 LR：建 DataLoader → 每个 epoch 先训练、再在验证集上评估 → **early stopping**：验证 loss 创新低就存 checkpoint，连续 3 个 epoch 没变好就停 → 最后读回最好的 checkpoint | 交叉熵：L08 第 7 页、L07 第 22 页；DataLoader：hw3 第 82 个 cell；`nn.CrossEntropyLoss`：hw3 第 88 个 cell；epoch 循环：hw3 第 90 个 cell；early stopping：L11 第 24 页 |
| `train_logistic_regression_fixed_epochs(...)` | L426–436 | 同样的训练，但固定训练若干个 epoch、不看验证集。用于最后在全部数据上重训 | 选好超参数后在全部数据上重训：L04 第 23 页 |
| `make_bucket_to_words(texts)` | L439–448 | 记录每个哈希桶里有哪些词，只用来打印结果 | — |
| `describe_model(model, bucket_to_words)` | L451–472 | 列出 LR 里最偏 Fox 和最偏 NBC 的词：权重差 `W[NBC] - W[Fox]`，正数偏 NBC，负数偏 Fox | 权重大小和模型的把握：L07 第 41–42 页 |

### 3.3 `main()`（L475–776）逐步说明

| 步骤 | 行号 | 做什么 | 出处 |
|---|---|---|---|
| 命令行参数 | L476–485 | `--csv`（url_train）、`--extra-csv`（extra_train）、`--output`、`--results-dir`、`--max-epochs`（30）、`--batch-size`（64）、`--seed`（42） | — |
| **Step 1** 读数据 | L491–524 | 两个 CSV 都用 `prepare_data` 处理，并记下每条来自哪个文件；去掉空标签的行；把标签变成数字（FoxNews=0、NBC=1） | 数据格式：Project_Intro 第 8 页；测试格式：Ed post #187 |
| **Step 2** 划分 | L526–566 | 按"来源 + 标签"分层，划分成 train/val/test = 80/10/10（16,640 / 2,080 / 2,080）；每段文字只哈希一次，后面重复使用 | train/val/test 划分：L04 第 18–20 页（第 19 页提到 80/10/10） |
| **Step 3a** 多数类基线 | L571–577 | 永远猜训练集里较多的那一类，作为最低标准 | 和简单基线比较：L04 第 29 页、L08 第 26 页 |
| **Step 3b** baseline 网络 | L579–601 | 用同样的标题文字和 baseline 原设置（5 个 epoch，Adam 1e-3）重训课程的网络，作为对比 | Project_Intro 第 15 页（折线图要包含 baseline） |
| **Step 4** 超参数搜索 | L603–642 | lr ∈ {0.1, 0.3, 1.0} × weight decay ∈ {0, 0.0001, 0.001, 0.01}，共 12 组。每组都从同一个随机种子开始训练，**只按验证集准确率**选最好的一组 | 超参数调优、log 尺度：L04 第 16 页；holdout 选参：L04 第 20 页；超参数网格搜索：L11 第 28–29 页；学习率：L05 第 25 页；选最大值的写法照 hw2 第 72 个 cell |
| AdamW 对比实验 | L644–658 | 用 AdamW（lr=0.01，wd=0.1）再训练一次，只作对比，不用于最终模型 | L10 第 42 页 |
| **Step 5** 评估 | L660–717 | 在验证集和测试集上算各项指标，存成 `metrics.csv`；打印准确率表、混淆矩阵，以及按来源（url_train / extra_train）和网站分开的测试准确率。**测试集只在这里看一次** | 测试集不能参与任何选择：L04 第 21 页；指标：L08 第 12–14、23–24 页 |
| **Step 6** 画图 | L719–752 | `learning_curves.png`：baseline 和 LR 的训练/验证 loss 及准确率曲线，标出 early stopping 的位置；`model_comparison.png`：各模型的折线图，包含 baseline | 画法照 hw3_skeleton.ipynb 第 90 个 cell；Project_Intro 第 15 页 4.1 节 |
| **Step 7** 最终模型 | L754–776 | 用选好的超参数和 epoch 数，在**全部 20,800 条**上重训 LR，打印最偏两边的词，写 `final_model_summary.txt`，保存 `model.pt` | L04 第 23 页 |

**为什么最终模型连测试集也一起拿来训练**：真正的测试集是排行榜上的隐藏数据。上面报告的准确率来自只用训练集训练的模型，所以仍然是公正的估计；最终提交的模型多用 10% 的数据，可能会稍好一点。

---

## 4. 目前的结果（`python train_baseline.py`）

| 模型 | 验证集 | 测试集 |
|---|---|---|
| 多数类 | 50.1% | 50.1% |
| Baseline 网络（同样数据重训） | 85.0% | 82.6% |
| LR + AdamW（对比，未采用） | 88.1% | 85.4% |
| **LR + SGD（最终）** | **88.4%** | **85.9%** |

- 选出的超参数：SGD，lr=1.0，weight_decay=0.0001，early stopping 停在第 16 个 epoch。
- 测试集按来源拆开：url_train 的 Fox 90.9%、NBC 97.1%；extra_train 的 Fox 83.1%、NBC 83.8%。
- 课程原来的 `model.pt` 在同一份测试集上只有 63.2%：它只见过购物类的 NBC，在 NBC 新闻上只对了 15%。

---

## 5. 概念出处汇总

| 概念 | 用在哪里 | 课件 / 作业位置 |
|---|---|---|
| 词袋（bag-of-words） | `bucket_ids_to_counts` | L20 第 5–6 页 |
| BoW 前的预处理（小写、去符号） | `preprocess._link_to_text` | L20 第 7 页；Project_Intro 第 16 页 4.3.1 节 |
| 文本的特征映射 | `bucket_ids_to_counts` | L02 第 58–63 页 |
| 哈希分桶（不存词表） | `_hash_token`、`texts_to_bucket_ids` | 课程 baseline 代码（`tested baseline/model.py`） |
| Logistic 模型、logits | `NewsClassifier` | L07 第 13–14 页 |
| 二分类交叉熵 | 训练的 loss | L07 第 22 页 |
| Softmax + 交叉熵 | `lr_probs`、训练的 loss | L08 第 7 页 |
| PyTorch 网络返回 logits；`eval()` + softmax 预测 | `forward`、`predict`、`evaluate` | L10 第 29–31 页 |
| 训练循环（zero_grad / backward / step） | `train`、`train_one_epoch` | L10 第 30 页；hw3 第 89 个 cell |
| Dataset / DataLoader | `UrlCountDataset`、`train_logistic_regression` | hw3 第 70、75、82 个 cell |
| Mini-batch SGD | `make_optimizer`、训练循环 | L10 第 36 页 |
| Adam / AdamW（对比实验） | `make_optimizer` 的 `"adamw"` | L10 第 42 页 |
| L2 正则 = weight decay，不正则化 bias | `make_optimizer` | L11 第 17 页；L06 第 21 页；hw2 第 50 个 cell |
| L2 正则 = 高斯先验（解释用） | — | L07 第 38–39 页 |
| Early stopping | `train_logistic_regression` | L11 第 24 页 |
| 学习率 | Step 4 | L05 第 25 页 |
| 超参数搜索、log 尺度、相同随机初始化 | Step 4、`set_seed` | L04 第 16 页；L11 第 28–29 页 |
| Train/val/test 划分 | Step 2 | L04 第 18–20 页 |
| 测试集不参与选择（validation hygiene） | Step 5 | L04 第 21 页 |
| 选好后在全部数据上重训 | Step 7、`..._fixed_epochs` | L04 第 23 页 |
| 和简单基线比较 | Step 3 | L04 第 29 页；L08 第 26 页 |
| 混淆矩阵、accuracy | `compute_metrics` | L08 第 12–14 页 |
| Precision / Recall | `compute_metrics` | L08 第 23–24 页 |
| 权重大小和模型的把握 | `describe_model` | L07 第 41–42 页 |
| 词袋式神经网络（baseline） | `HashedTextClassifier` | L20 第 11 页 |
| 折线图要包含 baseline | Step 6 | Project_Intro 第 15 页 4.1 节 |
| 每行一个输入；接口规定 | `preprocess._process`、`prepare_data` | Project_Intro 第 7–8 页 2.3 节 |
| 测试链接的格式 | `preprocess._link_to_text` | Ed post #187 |
