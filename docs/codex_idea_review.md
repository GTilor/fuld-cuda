# 审稿结论

**按现有提纲投稿，我会给 Weak Reject。值得继续做，但主问题应该收窄。** 最直接的原因是，小 batch 与稀有 token 的关系、同域组批与跨域混排、ResNet/ViT/Transformer 的 batch 对照，以及语言模型分块梯度噪声，分别已有相当接近的实验。把这些实验放到同一篇论文里，再加一个更快的核，仍然缺少一个能排除替代解释的结果。

**最值得做的问题是，在同一模型和 AdamW 状态下，仅改变梯度噪声尾部，能否预测并改变真实训练中的 loss spike？如果能，回落到零的更新函数是否比同尺度的单调软裁剪和硬裁剪更有效？** 这个问题有明确的反事实，也允许得出有价值的负结果。

仓库给出的 **242.4 GB/s** 是 Tesla T4 上 **100.7M 参数、FP32、20 B/参数逻辑流量**的单步结果，CUDA 核耗时 8.304 ms，比 fused SGD 的 8.764 ms 快约 5.5%。这是可信的系统工作起点，AdamW 多一组二阶矩状态，端到端成本需要另测。更值得注意的是，同一份记录的 MNIST 单种子扫描里，斜率匹配的 `Linear(0.51*v)` 有时追平或超过 \(\alpha=1.75\) 的有理核。**你们手上已有一条反证线索，部分收益可能来自更新尺度。** 这里的 T4 数字来自仓库记录。 [T4 微基准](./colab_t4_results.md#L54) · [MNIST 斜率对照](./colab_t4_results.md#L74)

## 1. 文献查重与现成实验

检索截至 **2026 年 11 月 26 日**。以下优先列出会改变研究设计的原始论文、图表和公开代码。2026 年预印本按其当前公开版本评价。

### 1.1 最接近的实验，已经覆盖了哪些主张

| 工作 | 已经做过的实验与结论 |
|---|---|
| **Teodora Srećković、Jonas Geiping、Antonio Orvieto，2025** | **最直接撞上“小 batch × 稀有 token”。** 160M Transformer 在 SlimPajama 上固定 1.3B token，扫 64、256、1024 条序列的 batch，并另做固定步数对照。§3.1、图 6–7 已用训练频率分桶测 PPL。大 batch 时 SGD 相对 Adam 的差距在低频桶更大，小 batch 时这一差距大幅收窄，但类别不平衡仍在。它还扩展到 FineWeb 和 1B 模型。主实验使用 raw gradient 全局裁剪、无 weight decay、Adam \(\beta_2=0.95\) 固定。所以剩下的问题是 **AdamW 自身跨域的 batch 效应由什么介导**。 [*Is your batch size the problem? Revisiting the Adam-SGD gap in language modeling*，§2–3](https://arxiv.org/html/2506.12543) |
| **Zeman Li、Yuan Deng、Peilin Zhong、Meisam Razaviyayn、Vahab Mirrokni，NeurIPS 2025** | **直接做了同域与混域组批。** PiKE 的 §2、表 1–2 和附录 G 比较每步随机选一个域、按域轮换、每步混域。在 mC4 多语言和 GLaM 六个英语域的设置中，混域方案整体更好。另测了域梯度余弦，GLaM 大多正对齐，多语言也少见强负对齐。GLaM 表 2 的平均验证 PPL 是 Mix **12.77**、轮换 **12.98**、随机单域 **12.99**。你们可以找小 batch 下的交互或反转，但“同域组批解耦冲突”已有方向相反的先验。 [*PiKE: Adaptive Data Mixing for Large-Scale Multi-Task Learning Under Low Gradient Conflicts*](https://arxiv.org/html/2502.06244) |
| **Chenxiang Zhang、Rustem Islamov、Enea Monzio Compagnoni、Jun Pang、Aurelien Lucchi、Antonio Orvieto，2026 预印本** | **已经做了 ResNet、ViT 和语言模型的 batch 对照。** 图 1 比较 FineWeb 的 GPT/GCNN、ImageNet 的 ViT/ResNet，并延伸到基因组和图。图 5 在重尾类别 ImageNet 子集上复现原差距，换现代 ViT 配方并加全局梯度裁剪后，Adam–SGD 的训练损失差距缩小约 **93%**。两项改动一起发生，单项归因仍待验证。近均匀的五符号基因组词表和无类别的图回归里也能看到 Adam 优势。 [*Beyond a Single Explanation of the Adam–SGD Gap*](https://arxiv.org/html/2606.14259) · [实验代码](https://github.com/orientino/gap) |
| **Dingzhi Yu、Hongyi Tao、Yuanyu Wan、Luo Luo、Lijun Zhang，2026 预印本** | **已经测了因果语言模型的坐标与矩阵块噪声。** 在 C4 上训练 nanoGPT，报告初始化时的坐标噪声直方图和 Gaussian Q–Q 图，并在多个 checkpoint 估尾指数，展示 attention 层坐标与矩阵块的噪声大小如何随梯度信号变化。还对比了 AdamW、Lion、Muon 等。你们的增量要来自**跨域、跨 \(B\) 的预先预测，以及对尾部的干预**。 [*Sign-Based Optimizers Are Effective Under Heavy-Tailed Noise*，§6、附录 E](https://arxiv.org/html/2602.07425) · [实验代码](https://github.com/Dingzhen230/Heavy-tailed-Noise-in-LLMs) |
| **Martin Marek、Sanae Lotfi、Aditya Somasundaram、Andrew Gordon Wilson、Micah Goldblum，NeurIPS 2025** | 在 FineWeb-Edu 的 30M 模型和 FineWeb 的 GPT-2 124M、GPT-3 1.3B 等设置里，把 batch 扫到 **1 条序列**。关键对照是按 **token 数**匹配 Adam 二阶矩半衰期。调好 \(\beta_2\) 后，许多原来显得不稳或吃亏的小 batch 配方变得有竞争力。1.3B 的大 batch 侧是默认 AdamW 基线，124M 实验做了更多 LR 调参，两个证据强度有区别。 [*Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful*](https://proceedings.neurips.cc/paper_files/paper/2025/file/dabfbf500318462382aa70a95466ad85-Paper-Conference.pdf) · [实验代码](https://github.com/martin-marek/batch-size) |
| **Matias D. Cattaneo、Boris Shigida，2026 预印本** | 已经直接研究 **Adam 的 batch、\(\beta_1/\beta_2\)、锐度与泛化**。包括 WikiText-2 上的 Transformer-XL，以及 DCLM 上 280M Llama3、约 25B token 的实验。他们发现，随噪声和 batch 改变，增大 \(\beta_2\) 对锐度偏置的作用方向可以反转。这给“低 \(\alpha\) 导致不稳定”的解释提供了一个必须排除的竞争机制。 [*The Effect of Mini-Batch Noise on the Implicit Bias of Adam*](https://arxiv.org/html/2602.01642) |

### 1.2 重尾争议中，哪些结论需要修正

| 工作 | 审稿时应当怎样使用 |
|---|---|
| **Umut Şimşekli、Levent Sagun、Mert Gürbüzbalaban，ICML 2019** | 用 Mohammadi 估计量分析 MNIST/CIFAR 上的 FCN 和 AlexNet 噪声，并给出 Lévy 动力学解释。重要的方法学限制是把多个坐标用于标量尾指数估计。不同坐标的尺度和相关性会进入结果。 [*A Tail-Index Analysis of Stochastic Gradient Noise in Deep Neural Networks*，§4](https://proceedings.mlr.press/v97/simsekli19a/simsekli19a.pdf) |
| **Jingzhao Zhang、Sai Praneeth Karimireddy 等，NeurIPS 2020** | 图 1–2 比较固定模型下的**噪声向量范数**。Wiki+Books 上的 BERT 比 ImageNet 上的 ResNet-50 更长尾，并验证了 ACClip 在 BERT 上的效果。这支持“厚尾可使裁剪有用”。架构与数据同时变化，所以这组图无法单独识别 attention 的影响。 [*Why are Adaptive Methods Good for Attention Models?*，§2、§5](https://arxiv.org/html/1912.03194) |
| **Jacques Chen、Frederik Kunstner、Mark Schmidt，OPT 2021；Kunstner、Chen、Jonathan Wilder Lavington、Schmidt，2023** | 从小 batch 增至全批，去掉抽样噪声后，若干 Transformer 实验仍有明显 Adam–GD 差距。后续工作发现全批 sign descent 可以补上大部分差距。**这反驳了“重尾噪声是 Adam 优势的必要条件”**，同时保留了它在具体随机训练条件下的作用。 [*Heavy-tailed noise does not explain the gap between SGD and Adam on Transformers*](https://opt-ml.org/papers/2021/paper55.pdf) · [*Noise Is Not the Main Factor Behind the Gap Between SGD and Adam on Transformers, but Sign Descent Might Be*](https://arxiv.org/html/2304.13960) · [2021 实验代码](https://github.com/jacqueschen1/adam_sgd_heavy_tails) |
| **Zeke Xie、Qian-Yuan Tang、Mingming Sun、Ping Li，NeurIPS 2023；Barak Battash、Lior Wolf、Ofir Lindenbaum，AISTATS 2024** | 两边都要复现。Xie 等用正式统计检验发现，**跨坐标**常显幂律长尾，按固定方向或迭代测的 mini-batch 噪声通常缺乏同样的幂律证据。Battash 等则对 CINIC-10 的 ResNet-18/34/50 和 CoLA 的 BERT，在固定参数处跨多个 batch 采样，发现允许各坐标有不同 \(\alpha_i\) 的稳定分布，对其数据拟合更好。两者共同推翻的是**把全网一个 \(\hat\alpha\) 当成普遍事实**的做法。 [*On the Overlooked Structure of Stochastic Gradients*](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d0b2eda0386f477ab14d7e181e16c899-Abstract.html) · [*Revisiting the Noise Model of Stochastic Gradient Descent*，§5、附录 A](https://arxiv.org/html/2303.02749) |
| **Mert Gürbüzbalaban、Umut Şimşekli、Lingjiong Zhu；Liam Hodgkinson、Michael Mahoney，ICML 2021** | 随机曲率带来的**乘性噪声**足以产生重尾迭代分布。前者在线性回归中给出机制，把尾指数和步长、batch 等联系起来。于是，观察到权重轨迹长尾，已不足以倒推出梯度噪声是 \(\alpha\)-稳定。用权重矩阵谱估尾又是另一项统计量。 [*The Heavy-Tail Phenomenon in SGD*](https://proceedings.mlr.press/v139/gurbuzbalaban21a.html) · [*Multiplicative Noise and Heavy Tails in Stochastic Optimization*](https://proceedings.mlr.press/v139/hodgkinson21a.html) · [Mahoney、Martin，ICML 2019，*Traditional and Heavy Tailed Self Regularization in Neural Network Models*](https://proceedings.mlr.press/v97/mahoney19a.html) |
| **Yan Pan、Yuanzhi Li，OPT 2022、扩展稿 2023；Yushun Zhang、Congliang Chen 等，NeurIPS 2024** | Pan & Li 做的是**实际更新方向的锐度**与逐坐标裁剪。Zhang 等做的是 **Hessian 分块异质性**，显示它能在受控问题上扩大 Adam 优势。两条工作都提供了在没有稳定噪声解释时依然成立的机制。只测 \(\lambda_{\max}\) 会漏掉更新到底走向了哪个方向。 [*Toward Understanding Why Adam Converges Faster Than SGD for Transformers*，2022 版](https://opt-ml.org/papers/2022/paper99.pdf) · [2023 扩展稿](https://arxiv.org/abs/2306.00204) · [*Why Transformers Need Adam: A Hessian Perspective*](https://arxiv.org/abs/2402.16788) |
| **Frederik Kunstner、Robin Yadav、Alan Milligan、Mark Schmidt、Alberto Bietti，NeurIPS 2024；Kunstner、Francis Bach，2025** | 前者在 WikiText-103 上按词频拆 GPT-2 的训练损失，并在**确定性的合成 softmax 回归**里也复现稀有类学习慢。后者在线性 bigram 模型里分析 Zipf 指数如何影响 GD 与 sign descent 的迭代复杂度。这给的是**类频率、优化几何与进展速度**的机制。由它推出梯度噪声的稳定指数，还缺一个独立推导。 [*Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models*，图 1、4](https://arxiv.org/html/2402.19449) · [*Scaling Laws for Gradient Descent and Sign Descent for Linear Bigram Models under Zipf’s Law*](https://arxiv.org/abs/2505.19227) |

还有两个需要正面引用的反例。**Jingfeng Wu、Wenqing Hu 等**用保留噪声结构的替代分布，在其视觉实验中复现了 SGD 的泛化收益。**Samuel Smith、Erich Elsen、Soham De**则发现，在同更新步数、甚至大 batch 训练损失更低时，小或中等 batch 仍可有更好的测试表现。因此，“小 batch 的**所有**收益都来自多走几步”和“收益**必须**依赖重尾”都超出了证据。**Pan Zhou、Jiashi Feng、Chao Ma 等**关于 SGD 比 Adam 更快出盆地的结论，则限于其 Lévy 近似和盆地假设，最快出盆地、最低验证损失和最稳定预训练是三个不同目标。 [Wu 等，ICML 2020，*On the Noisy Gradient Descent that Generalizes as SGD*](https://proceedings.mlr.press/v119/wu20c.html) · [Smith 等，ICML 2020，*On the Generalization Benefit of Noise in Stochastic Gradient Descent*](https://proceedings.mlr.press/v119/smith20a.html) · [Zhou 等，NeurIPS 2020，*Towards Theoretically Understanding Why SGD Generalizes Better Than ADAM in Deep Learning*](https://arxiv.org/abs/2010.05627)

### 1.3 Batch 标度、人工注入与 Fractional Adam 的近邻

- **Batch 标度已经很拥挤。** McCandlish、Kaplan、Amodei 与 OpenAI Dota Team 的 2018 工作是区间外的直接先导。**Christopher Shallue、Jaehoon Lee 等**在 JMLR 2019 已比较达到同一目标所需的步数和样本量，发现 LR 线性缩放只在部分设置成立。**Hanlin Zhang、Depen Morwani 等**在 ICLR 2025 对 C4 上的 85M–1.2B LM 拆开模型规模与数据预算。**William Merrill、Shane Arora、Dirk Groeneveld、Hannaneh Hajishirzi**在 NeurIPS 2025 对 OLMo 1B/7B 测到临界 batch 随训练过程上升，而 McCandlish 式 GNS 在那些实验中低估临界 batch 数个数量级。**Shane Bergsma、Nolan Dey 等**还表明 AdamW 的 weight decay 随 batch 改变需要重新配平。 [*An Empirical Model of Large-Batch Training*](https://arxiv.org/abs/1812.06162) · [*Measuring the Effects of Data Parallelism on Neural Network Training*](https://jmlr.org/papers/v20/18-789.html) · [*How Does Critical Batch Size Scale in Pre-training?*](https://arxiv.org/html/2410.21676) · [*Critical Batch Size Revisited*，图 2–3](https://arxiv.org/html/2505.23971) · [*Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training*](https://arxiv.org/abs/2505.13738)
- **2026 年已有人用噪声模型指导动态 batch。** **Arda Fazla、Antesh Upadhyay、Ege C. Kaya、M. Berk Sahin、Abolfazl Hashemi**在 C4 上做了 OLMo2-100M/600M/1B 的固定 token 对照。他们的 *unbounded variance* 指二阶矩随参数离初始化的距离增长，仍以固定参数处的二阶矩建模。**Niccolò Ajroldi、Diana Alexandra Onuțu 等**公开了在 Nemotron-CC 高质量子集上从 47M 到 1.7B 的 LR–batch 网格、checkpoint 和评估。两篇都可作现成基线。我在所核查的公开实验里，尚未找到用**同一 tokenizer、模型、更新预算对照和矩时间尺度**，从多个真实文本域的条件噪声尾部出发，成功预测留出域最优 AdamW batch 或 LR 的结果。 [Fazla 等，2026，*Why Does Adaptive Batching Help LLM Pretraining? A Perspective from Unbounded Variance*](https://arxiv.org/html/2610.02355) · [Ajroldi 等，2026，*Deriving Scaling Laws for OpenEuroLLM Models: Learning Rate, Batch Size and Loss*](https://arxiv.org/html/2608.28308)
- **加稳定噪声、再测逃逸或锐度，已有直接先例。** **Şimşekli、Lingjiong Zhu、Yee Whye Teh、Gürbüzbalaban**的 FULD 在 §4.1 已用注入的 \(\alpha=1,1.9\) 噪声比较四次势下的校正与未校正动力学。§4.2 则用 MNIST/CIFAR-10 的 mini-batch 自带随机性训练全连接网。**Thanh Huy Nguyen、Şimşekli 等**做过离散 SGD 与 Lévy SDE 的逃逸比较。**Xingyu Wang、Sewoong Oh、Chang-Han Rhee**进一步分析了截断重尾下的盆地选择。**Bodu Gong、Gustavo Enrique Batista、Pierre Lafaye de Micheaux**已经按锐度阶段调整向 SGD 注入的噪声尾部。新意需要来自**真实 LM 噪声的校准、同预算干预，以及与 AdamW 强基线的比较**。 [*Fractional Underdamped Langevin Dynamics: Retargeting SGD with Momentum under Heavy-Tailed Gradient Noise*，ICML 2020](https://proceedings.mlr.press/v119/simsekli20a/simsekli20a.pdf) · [*First Exit Time Analysis of Stochastic Gradient Descent Under Heavy-Tailed Gradient Noise*，NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/a97da629b098b75c294dffdc3e463904-Abstract.html) · [*Eliminating Sharp Minima from SGD with Truncated Heavy-tailed Noise*，ICLR 2022](https://arxiv.org/abs/2102.04297) · [*Adaptive Heavy-Tailed Stochastic Gradient Descent*，2025](https://arxiv.org/abs/2508.21353)
- **Fractional Adam 这个名字已有先例，数学来源不同。** **Shin、Darbon、Karniadakis**的 2023 *Accelerating Gradient Descent and Adam via Fractional Gradients* 用的是 Caputo 分数阶导数。重尾稳健基线更接近 **Savelii Chezhegov 等**的 Clip-Adam-Norm，及 **Mitchell Wortsman 等**的 StableAdamW 更新裁剪、**Guoxia Wang 等**的 AdaGC。**Dingzhi Yu 等**在 2026 年给出 AdamW 分母长期记住异常值的障碍；随后 **Yijiang Pang**在 UAI 2026 给出了使用**全向量共享分母**的 Adam 的重尾收敛结果，覆盖条件与常用逐坐标 AdamW 有区别。**Zhiwei Bai、Zhangchen Zhou 等**又在 ICML 2026 实证展示，二阶矩追踪失配本身即可诱发 spike。我没有找到公开论文已经把 FULD 的稳定密度 score 按你们拟议的方式接入逐坐标 AdamW，并通过匹配尺度的形状消融证明其收益。这个空隙很窄，但具体。 [Shin 等，*Accelerating Gradient Descent and Adam via Fractional Gradients*](https://www.sciencedirect.com/science/article/pii/S0893608023000023) · [Chezhegov 等，ICML 2025，*Clipping Improves Adam-Norm and AdaGrad-Norm when the Noise Is Heavy-Tailed*](https://proceedings.mlr.press/v267/chezhegov25a.html) · [Wortsman 等，NeurIPS 2023，*Stable and Low-Precision Training for Large-Scale Vision-Language Models*](https://arxiv.org/abs/2304.13013) · [Wang 等，2025，*AdaGC*](https://arxiv.org/abs/2502.11034) · [Yu 等，*Open Problem: Is AdamW Effective Under Heavy-Tailed Noise?*](https://arxiv.org/abs/2606.23676) · [Pang，*The Convergence Behavior of Adam under Heavy-Tailed Noise*](https://proceedings.mlr.press/v337/pang26a.html) · [Bai 等，*Adaptive Preconditioners Trigger Loss Spikes in Adam*](https://proceedings.mlr.press/v306/bai26o.html)

## 2. 理论上最容易被审稿人打穿的地方

### 有限语料上的“稳定重尾”只能是有限尺度模型

有限词表并不会使交叉熵全局有界。\(\ell=-\log p_y\)，当 \(p_y\to0\) 时可任意大。对 logits 的梯度 \(p-e_y\) 有界，但对参数的梯度是 \(J_\theta^\top(p-e_y)\)，还受模型 Jacobian 影响。另一方面，**固定有限的 \(\theta\)、有限训练集、有限有效随机结果，并且每个梯度都有限**时，抽样梯度只有有限个取值，所有矩都有限。对固定语料有放回独立采样，充分大的 \(B\) 下适用经典 CLT。无放回时在全批处噪声归零。这个结论与实际可用 batch 范围内出现很长的尾部可以同时成立。 [Yixin Wu、Rui Luo、Chen Zhang、Jun Wang、Yaodong Yang，2021，*Revisiting the Characteristics of Stochastic Gradient Noise and Dynamics*](https://arxiv.org/abs/2109.09833) · [Abhishek Panigrahi 等，2019，*Non-Gaussianity of Stochastic Gradient Noise*](https://arxiv.org/abs/1910.09626)

建议写成 **“在给定 checkpoint、模块、投影、采样方式和分位区间内，观测到有效尾指数 \(\alpha_{\mathrm{eff}}\)”**。同时报告尾拟合区间、分位数和随 \(B\) 的变化。Zipf 的指数描述 token 的**频率排名**，这里的指数描述**中心化梯度的幅值概率**。两者之间需要模型与数据生成机制。尤其是，若把未截断稳定变量当作零均值噪声，须取 \(1<\alpha\le 2\)；\(\alpha\le1\) 时对称性只给出中心位置，通常的期望不存在。

### 即便假设精确稳定噪声，也推不出你们的 LR 标度

令 \(B\) 是独立采样单元数，每个单元有 \(L\) 个有效 token，总 token 数为 \(T\)，更新次数 \(K=T/(BL)\)。在**固定参数、固定平均梯度 \(\mu\)、无动量的 SGD**近似下，对某一固定投影，若独立单元噪声 \(\xi_i\sim S\alpha S(\sigma)\)，则

\[
\bar\xi_B\overset d=B^{1/\alpha-1}\xi_1,\qquad
\operatorname{scale}\!\left(\eta\sum_{t=1}^{K}\bar\xi_{B,t}\right)
=\eta K^{1/\alpha}\sigma B^{1/\alpha-1}
=\frac{\eta}{B}\sigma(T/L)^{1/\alpha}.
\]

由此得到两个不同答案。

- **固定单步噪声幅度**时，\(\eta\propto B^{1-1/\alpha}\)。
- **固定 token 内的累计噪声幅度和一阶漂移**时，这个冻结近似给出 \(\eta\propto B\)，因为累计漂移也正比于 \(\eta K\)。同一组样本在同一个 \(\theta\) 上取梯度时，按 \(\eta/B\) 匹配后，累加结果甚至与组批方式无关。真实训练中的区别从参数移动、优化器状态和非线性开始。

所以，\(\eta\propto B^{1/\alpha}\) 可以放进预注册的候选网格，**广义 CLT 本身不支持用它解释曲线坍缩**。实际文本还有文档内相关、不同长度和随 \(\theta_t\) 变化的噪声方向。严格的吸引域结论也可能带慢变因子。对 Adam，Malladi、Lyu、Panigrahi、Arora 的有限方差 SDE 结果是在特定条件下**联合**变换 \(\eta'=\sqrt{\kappa}\eta\)、\(\beta_i'=1-\kappa(1-\beta_i)\)、\(\epsilon'=\epsilon/\sqrt{\kappa}\)。把 \(\sqrt{\kappa}\) 换成 \(\kappa^{1/\alpha}\) 需要新的论证。 [Malladi 等，NeurIPS 2022，*On the SDEs and Scaling Rules for Adaptive Gradient Algorithms*，定义 5.2](https://arxiv.org/html/2205.10287)

AdamW 的自归一化提供一个直接反例。忽略 \(\epsilon\) 时，把整段梯度历史乘 \(c>0\)，一阶矩乘 \(c\)，二阶矩平方根也乘 \(c\)，更新方向的坐标值相同。极端地，\(\beta_1=\beta_2=0\) 时，更新就是 \(\operatorname{sign}(g_t)\)。中心对称、纯噪声坐标的 sign 在任意 \(B\) 下都各半。真实训练改变 \(B\) 会改变**信噪比、方向和异常值留在二阶矩里的时间**。因此，需要研究这些量经过 AdamW 后还剩下什么。

### 稀有 token 与域冲突，各有一个更简单的解释

**稀有 token 的“淹没”需要定义到更新层面。** 在独立 token 的简化例子里，若某 token 频率为 \(p\)，batch 中出现 \(n\) 次，则 \(\mathbb E[n/B]=p\)，与 \(B\) 无关。给定总 token 数 \(T\)，含该 token 的更新数期望为 \((T/B)[1-(1-p)^B]\)。当 \(pB\ll1\)，这个数近似 \(Tp\)。可能真正变化的是一次出现时的幅值、重复出现被合成一次更新、稀疏输入 embedding 的动量衰减，以及裁剪后的方向。大梯度也可能来自一个**有学术或任务价值的罕见样本**。这正是“去尖峰”和“学长尾”可能冲突的地方。

**同域组批即使没有梯度冲突，也会改变噪声。** 令域均值梯度为 \(\mu_d\)、域内协方差为 \(\Sigma_d\)，域权重为 \(\pi_d\)。在固定参数、有限方差、域内独立抽样的模型里，

\[
\begin{aligned}
\operatorname{Cov}(g_B^{\text{每步一个域}})
&=\frac{\mathbb E_d\Sigma_d}{B}+\operatorname{Cov}_d(\mu_d),\\
\operatorname{Cov}(g_B^{\text{逐样本随机混域}})
&=\frac{\mathbb E_d\Sigma_d+\operatorname{Cov}_d(\mu_d)}{B}.
\end{aligned}
\]

每步按固定比例分层混域，还能去掉域比例波动对应的后一项。**哪怕域梯度都正对齐，单域步也会有一个不随 \(B\) 缩小的域间波动项。** 因此，一个同域 vs 混域的损失差，无法独自识别“冲突解耦”。至少要测独立参考域梯度与实际更新的 \(g_d^\top\Delta\theta\)，以及域内中心化和混合中心化后的残差。

### `FractionalAdamW` 最大的漏洞在于，回落可能从未发生，也可能压掉正确信号

FULD 中 \(\phi_\alpha(v)=-\partial_v\log p_\alpha(v)\) 用来把**速度**变成**位置增量**。稳定驱动、速度阻尼、动能和位置漂移共同给出其不变分布结论。将其中一项接到 AdamW 后，得到的是一个可检验的更新函数，其保证需要从新递推式出发。局部斜率可用
\[
\psi_{\alpha,s}(u)=s\,\phi_\alpha(u/s)/\phi_\alpha'(0)
\]
归一化为 1，\(s\) 明确控制进入回落的尺度。先写清楚 \(u\) 是 raw gradient、动量，还是 AdamW 归一化后的更新。三者会给出不同算法。 [FULD，定理 3、式 19、22](https://proceedings.mlr.press/v119/simsekli20a/simsekli20a.pdf)

1. **直接接在 AdamW 更新后，可能根本用不到回落。** 令 \(u_{t,j}=\hat m_{t,j}/(\sqrt{\hat q_{t,j}}+\epsilon)\)，标准零初始化、偏差校正且 \(\beta_1^2<\beta_2\) 时，对历史梯度用加权 Cauchy–Schwarz 可得
   \[
   |u_{t,j}|
   \le
   \frac{1-\beta_1}
   {\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}}.
   \]
   对 \((0.9,0.95)\)，上界约 **1.165**。按你们 `author, α=1.75` 的有理系数求导，正半轴首个峰值约在 **1.718**。直接套用，或仅匹配原点斜率且取 \(s=1\)，**所有坐标都留在上升段**。任何收益至多支持该范围内的非线性缩放。应报告实际进入下降段的坐标比例，以及这些坐标对更新和损失的贡献。 [有理系数](../fuld_cuda/rational.py#L21)
2. **进入下降段后，大而正确的梯度也会被压小。** 取斜率归一的 Cauchy score \(\psi(x)=x/(1+x^2)\)。真实标量梯度为 \(+1\)，噪声等概率取 \(\pm10\)。那么 \(\mathbb E[\psi(1+\xi)]=(\psi(11)-\psi(9))/2<0\)。这个对称、零均值噪声例子连期望更新方向都能翻转。即使完全没有噪声，持续的大梯度通过 \(O(1/|u|)\) 区间时也会变小。硬裁剪和单调软裁剪在这个区间仍保有饱和幅值。
3. **放在更新之后，异常值照样进入 \(\hat q_t\)。** 如果 spike 或后续停滞由分母记忆引起，尾部滤波的位置比公式更重要。最少比较一次「raw 梯度先变换，再写入两组矩」和「两组矩正常写入，仅变换最终更新」。在前一种位置，简单常数缩放还可能被 Adam 的自归一化抵消。**原点斜率匹配只能解决局部尺度的一部分**，还需要配平正常区间的更新分位数，比较同量级的硬裁剪、单调软裁剪和简单 Cauchy 回落。 [Bai 等，ICML 2026，*Adaptive Preconditioners Trigger Loss Spikes in Adam*](https://proceedings.mlr.press/v306/bai26o.html)

## 3. 三种架构与测量协议的陷阱

| 环节 | 最容易得到的假结果 | 必要控制 |
|---|---|---|
| **ResNet / BatchNorm** | train-mode BN 让样本的前后向依赖同批其他样本。改物理 microbatch 会同时改变归一化、目标及其噪声。把不同 BN 分组得到的梯度直接当成同一组独立单样本梯度，会误用 CLT。 | 固定 **BN 统计组大小**，用累积改变 optimizer batch。再做固定统计的 BN 或 GroupNorm 对照，分别报告真实 train-mode BN 条件下测得的结果。 [Siyuan Qiao 等，2019，*Micro-Batch Training with Batch-Channel Normalization and Weight Standardization*](https://arxiv.org/abs/1903.10520) |
| **ViT / Attention** | 用 ViT 与 ResNet 的差异归因于 attention。softmax 的 Jacobian 是 \(\operatorname{diag}(p)-pp^\top\)，趋近 one-hot 时它反而趋近零。大投影梯度还可能来自 Q/K 范数、残差路径、损失尺度和少数头。 | 同图像集、augmentation、loss 和训练阶段。分别记录 Q、K、V、输出投影、FFN 的梯度及 Q/K 范数、logit 幅值与逐头熵。视觉架构比较放在语言模型的因果结果之后。 [Zhang 等，2026，*Beyond a Single Explanation of the Adam–SGD Gap*，§4.1–4.3](https://arxiv.org/html/2606.14259) |
| **文本 Transformer** | 把上下文中的 token 当独立样本，把序列长度或跨文档注意力改变解释成 \(\alpha\) 改变。输入 embedding 很多坐标出现零，绑定 LM head 又会引入稠密输出梯度。合起来拟一个指数会掩盖两者。 | 固定 tokenizer、loss mask、有效 token 数、context 和 packing 边界。以文档或可独立采样的序列为统计单元，分别报告输入 embedding 与输出 head 的贡献、零值比例，以及活跃条件下的尾部。 |
| **锐度与泛化** | 用全局 \(\lambda_{\max}\) 解释某次更新，或者用更低的末点验证损失直接宣称更平坦、泛化更好。训练损失、尺度对称性和更新方向都会干扰比较。 | 在同一独立 probe 上报 \(g^\top\Delta\theta\)、\(\Delta\theta^\top H\Delta\theta/\|\Delta\theta\|^2\)，必要时加 Adam 预条件后的曲率。SAM 式邻域锐度用同一相对扰动半径。比较固定 token 下的验证 NLL，并另给匹配训练损失时的验证差。 [Pan、Li，2023](https://arxiv.org/abs/2306.00204) · [Maksym Andriushchenko、Francesco Croce、Maximilian Müller、Matthias Hein、Nicolas Flammarion，ICML 2023，*A Modern Look at the Relationship between Sharpness and Generalization*](https://proceedings.mlr.press/v202/andriushchenko23a.html) |

**Mohammadi 估计量建议只作交叉检查。** 它比较 \(\log|\sum_{i=1}^k X_i|\) 与 \(\log|X|\) 的均值之差，除以 \(\log k\)，在独立同分布的对称稳定设定下估 \(1/\alpha\)。一个足以击穿错误用法的例子是，组内 \(k\) 个 \(X_i\) 全是同一个 Gaussian 随机变量。组和为 \(kX\)，估计量会给 \(\hat\alpha=1\)，尽管边际完全是 Gaussian。跨坐标拼接、同一文档的切片、沿一条轨迹采相邻步，都可能引入部分版本的这个问题。Embedding 的零值还会直接使取对数失效。 [Şimşekli 等，ICML 2019，式 15](https://proceedings.mlr.press/v97/simsekli19a/simsekli19a.pdf)

我会要求三个可复现的量，分别是固定 checkpoint 与方向下的 **raw 残差**，固定 checkpoint **和优化器状态**下重采样得到的 **更新残差**，以及多个独立训练轨迹上的 **时间窗口统计**。权重谱另行报告。参考均值用独立大样本分域估计，再用不同样本量复核中心化误差。拟合用留出样本检查尾分位、Q–Q 图、截断重尾和异方差 Gaussian 混合，并按文档与训练种子给区间。**用 \(\hat\alpha\) 预测另一个 \(B\) 的分位数，比多画十张尾指数热图更有说服力。**

## 4. 真正的研究空隙

**主贡献应当是“真实文本域的条件噪声尾部，能否解释并预测可干预的 AdamW 失稳”。** 这个命题有两个可以独立成立的结果。

- **测量结果。** 在同一 checkpoint 上，用独立文档采样、固定 tokenizer 和 context，把域内残差与域间均值区别开。检验一种有限尺度的尾模型，能否对**未见过的 batch 和 held-out 域**预测分位数、异常更新率或 spike 风险，并优于方差、稳健尺度、域比例波动和曲率基线。连噪声分位数都预测不了时，直接回归“最优 LR 对 \(\hat\alpha\)”的证据很弱。
- **算法结果。** 在**配平预算、更新尺度与异常值方向**后，证明回落型更新只在某类冲击下有优势，并给出大而一致的信号被压制时的失败区间。若 FULD score 胜过 clip，但与简单 Cauchy 相同，贡献是**回落机制**。若还能根据独立测得的尾部，预测应选哪种 score 或阈值，并在留出域重现，这才给“Fractional”增加实质内容。

**删去**首稿里的三架构全扫描、全模型单一 \(\alpha\)、通用 \(\eta\propto B^{1/\alpha}\) 和“同域天然解冲突”这四个主张。词频分桶保留为诊断，CUDA/Triton 保留为实现贡献。它们都可以加强一条已经站住的因果主线。

## 5. 我会要求的最小决定性实验

### 第一阶段 · 先把可预测性做出来

选一个 **50–150M decoder-only Transformer**，两个真域，例如百科与代码，外加一个能独立调整 token 频率和噪声尾部的合成任务。两真域共享 tokenizer 和上下文长度，从同一初始化与若干共享 checkpoint 取探针，选少量 Q/K/V、FFN、embedding/head 模块。以独立文档或仓库为采样单位，测四档 \(B\)，例如 \(1,4,16,64\) 条定长序列。在前几档拟合，用留出的 \(B\) 检验
\[
Q_p(|u^\top(g_B-\mu_d)|)\propto B^{1/\alpha-1}
\]
是否对多个 \(p\) 同时成立，还要检查尾部分位数比例是否稳定。**如果文档重采样后，跨域斜率差异消失，或者 \(B^{-1/2}\) 加上文档相关已能解释数据，就砍掉跨域稳定标度律。**

### 第二阶段 · 固定 token 和步数，用噪声做因果对照

这是最关键的一组。由同一 checkpoint **连同 AdamW 状态**分叉，每步用**同一个大 batch 梯度**，保持 \(B\)、token、更新次数和数据流一致。先做无注入、Gaussian、若干 \(1<\alpha<2\) 的稳定噪声，匹配中位绝对幅值或 IQR，并扫少量幅度。稳定噪声与 Gaussian 无法用同一个方差配平，也别让独立坐标注入顺带改变尖峰方向。

更有说服力的主实验是**用真实残差构造配对的尾部替换**。让两臂共享中心样本、极端事件发生时刻和模块方向，仅在极端事件上替换幅值分布。再做一组有界扰动，使二阶矩也可配平。训练跑完以后，补一个反向验证：从真实小 batch 检出的冲击点分叉重放，将极端残差削弱，观察**同一批独立 probe**上的 loss jump 是否减少。这样既测到加入尾部的效应，也测到减弱真实尾部的效应。单独看训练 batch 的 loss 会把“碰到难样本”和“这一步把模型推坏了”混在一起。

### 第三阶段 · 让回落函数赢得足够干净

- **主比较。** 用调好的 AdamW、同插入位置的逐坐标硬裁剪、同原点斜率及近似峰值的单调软裁剪、简单 Cauchy 回落，以及你们的有理 score。另给一个有竞争力的现成稳定基线，例如 StableAdamW 或 AdaGC。如果已将有理 score 归一到单位斜率，最终更新位置的 `Linear-matched` 就是恒等对照。
- **配平。** 固定 token 预算的 batch sweep 和固定步数 sweep **都做**，分别报告。因为 \(T=BLK\)，真实改变 \(B\) 时只有两者之一能锁住。上一步固定 \(B\) 的尾部干预，才同时锁住两者。对跨 \(B\) 的 AdamW 对照，至少配平二阶矩 token 半衰期 \(\beta_2=2^{-BL/h_2}\)，给 \(\beta_1\) 合理搜索预算，并检查累计衰减 \(\prod_t(1-\eta_t\lambda_t)\)、warmup 和实际更新分位数。早期试验可以共用种子与数据流做配对，最终胜负用独立种子复验。
- **裁决。** 预注册「**重尾条件下有理 score 相对最佳裁剪的收益，是否大于轻尾条件下的收益**」。主指标用验证 NLL 与预定义的 spike 发生率和严重度。辅指标用独立 probe 的更新后损失、\(\hat q_t\) 恢复时间、回落触发率，以及按**训练频率**分桶的验证 NLL。频率桶同时报 token 质量占比，用 \(\exp(\text{平均 NLL})\) 得桶 PPL。若只是 spike 变少，低频桶 NLL 或持续同向信号的学习明显变差，应把结果写成可测的稳定性–学习速度权衡。

### 第四阶段 · 只有主结果成立，才扩展到域混排和硬件

对域混排直接复用 PiKE 的结构。固定每个窗口的文档集合、各域 token 数、\(B\) 和更新数，比较固定比例混域、随机混域和窗口内平衡的单域步。**同一批文档的顺序**也要可复现。结合 \(g_d^\top\Delta\theta\) 和域间波动项，才能判断变化来自冲突、域比例噪声还是动量历史。硬件端则在 AdamW 的实际状态布局和精度上，与 fused AdamW 比单步延迟、端到端 tokens/s 及达到同一验证损失的用时。

**我会用一个结果决定是否扩大投入**。在固定 \(B\)、token、更新数、初始状态和噪声中心尺度的配对实验里，回落型更新需要比调好的单调裁剪更能降低重尾冲击的真实损失后果，同时保住低频 token 的学习。这个结果若能跨域复现，有独立的优化论文价值。若收益随尺度匹配消失，或只在人工注入下出现，把贡献收在 FULD 的数值实现与系统加速，更符合现有证据。
