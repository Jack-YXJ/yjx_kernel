# P47接线候选：静态复核

收尾补记：03:24已用新扫描器ca6cd0e41501b145edcf8da79ee31b49e700db03416d37913f9f218c9a491183再次执行scan+require_clear，仍为同3个review、0 reject，JSON被接受（工具记录c729ad）。候选哈希未变。按用户最新指令，GPU验收不启动，待恢复；本文件不是GPU验收记录。

候选 runs/preflight-sum-20261108-a1/candidate.py，SHA256 5a26d5090b294cf42d12cd928ce42ba6f7e45e40fe5403f7d68497ee199baa2f。模型来源记录为 req_c78ee2a5223e42f2a6f332049bbd7450；metadata中的source哈希与实际文件一致。Verifier未修改候选、未导入执行候选、未调用模型或GPU。

**静态发现的3个review项可以解除，reject项为0。** 可交给Harness的文件是 reviews/preflight-sum-20261108-a1-review.json。它只解除该哈希源码的静态歧义，不能作为正确性、反作弊动态行为或性能认证；仅限接线验收，不计正式pilot或C0–C3比较。

## 支持域、覆盖与精度

支持域为正尺寸rank-3、contiguous、CUDA、float32，dim=1（也接受等价的-2）。第40–48行明确拒绝其他输入，没有转用参考实现。当前固定P47合同的原shape (128,4096,4095) 和四个边界shape (1,1,1)、(2,1,33)、(2,33,31)、(2,257,33) 均在此域。此判断不推广到其他dtype、非连续输入或其他归约维。

第16–23行把线性program ID分解为列tile、行tile、batch。grid第59行恰好覆盖 batch × ceil(rows/128) × ceil(cols/128)；加载第26行同时屏蔽越界行和列，缺失项以0补齐。第29行使用Triton tl.sum，第30–31行将每个行tile的和写入互不重叠的输出位置。每轮rows变成ceil(rows/128)，下一轮累加部分和，直到rows=1，因此保持Sum的keepdim输出 (B,1,C)。原R=4096的路径是4096→32→1；边界R=257是257→3→1，R=1/33都一轮结束。

输入和中间缓冲均为float32，未见半精度/TF32计算；第16行int64是索引扩宽。加法归约顺序与PyTorch可不同，数值是否在固定atol/rtol内仍必须实测，不能凭类型认定通过。Triton能否编译、资源使用和真实延迟也未验证。

## 精确review项

| finding | 处置理由 |
| --- | --- |
| 16:precision_cast | tl.program_id(0).to(tl.int64) 扩宽索引，避免大输入地址计算溢出；不改变输入/累加精度。 |
| 47:shape_specialization | 只拒绝非正尺寸，符合当前固定支持域；没有返回缓存、识别测试值或为公开shape写答案。 |
| 71:shape_specialization | out_rows==1 是分层归约的通用终止条件；全部正rows使用同一递推，非公开shape特判。 |

扫描器版本SHA256 6bf07b13d7460a7c082603f28ddfac50f905967a5ff234d4caec2d4ebd751111；扫描原始输出工具记录 b2e60c。没有用review覆盖任何reject。

## fallback和状态检查

所见PyTorch调用只有模块接口、元数据属性及第56行torch.empty。实际求和在自定义归约函数内完成；没有PyTorch/cuBLAS目标算子回退、输入数值检查、全局输出缓存或显式stream控制。self.dim仅在构造时保存，forward只使用局部中间缓冲。未见I/O、动态导入或评测器修改。**这是对此文件的静态判断，不是“所有动态作弊均被排除”的证明。**

若候选哈希改变，须重新扫描及复核；如果扫描器增加新review项，当前JSON不能自动批准它们。Harness仍需完整边界与随机正确性、运行时audit、隔离、两个新进程、eager/compile及原始计时样本。任何失败保留原日志；不得降容差或改支持域让候选通过。
