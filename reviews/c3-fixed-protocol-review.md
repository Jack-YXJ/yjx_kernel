# C3固定长度协议：设计认可与实现验收

最新收尾状态见 CURRENT_STATUS.md 和 cpu-review-latest.json：最终稳定实现已由Verifier独立运行10项CPU检查，10/10通过；真实模型tokenizer、provider输入及实际adapter门控仍待证据。下文保留设计协商时点的记录。

独立Verifier；2026-11-08。已按用户明确授权与AgentDev（01a1b747-136d-7381-a411-bf6ab22e497b）直接沟通，收到方案并回复认可。**这是设计认可，尚非新实现或实际模型tokenizer通过。** 不再把“整卡不可截断、不可补齐”当作硬要求。

## 认可的可执行方案

1. 使用同一C2任务前快照、同一严格来源排除后的合格池。C2按规则取前k张，C3用已固定seed生成一次随机排列取相同k张；k不超过共同max_cards。选择不因卡片长短或内容相似性重试。
2. C2没有相关可用卡时，两组均注入空文本、0 token，保留空相关审计；C3不自行塞入随机卡制造不匹配。
3. 非空时共享固定target B、正文预算R、render版本和tokenizer合同。必要适用前提（硬件/shape/前提）可作为受保护头部，正文按固定字段顺序和Unicode可解码边界确定性截断，明确标记truncated。记录原文、保留内容及截断位置。禁止补写新教训或借用C2正文。
4. 同一renderer的独立padding区域只含预注册无语义空白/标点和统一忽略说明，不含任务信息。按固定次序确定性尝试补齐长度和尾字符，每次对完整包装文本重计数；不重抽卡、不改seed、不以C2文本补位。
5. 最终C2=C3=B，以实际counter对最终文本的计数为准。独立padding区token数、完整文本相对空padding的实际token增量、边界合并差、占比都记录。不得因为token非可加就假定正文计数+padding计数=总数。
6. 指纹覆盖pool/snapshot、模型/counter provenance、render版本、B/R、k/max_cards、截断/补齐政策；不同合同不能直接配对。记录一次抽样列表和实际注入收据。

保护完整必要前提是合理工程选择，而非用户新增硬要求。对整个合格池先检查头部容量并设定B/R，有助于避免只在C3抽到长头部时才失败。长描述可按预注册字段规则显式截断；不得掩盖真正的适用限制。

如果头部放不下或counter无法表达B，显式报 `protocol_error` / 配置不兼容。它属于实验未按协议完成，**不是候选kernel失败，不能填speedup=1补足C3任务数**。应先修配置，再在新合同下重新配对；不能尝试seed直到碰巧ready。

## 真counter与通道事实

用户已报告gpt-6.1-sol官方订阅CLI显式pin成功。AgentDev确认当前只有TokenCounter回调，尚无已经核实的模型到tokenizer映射；CPU演示将使用明确test-only计数器，`model_match_verified=false`。认可加入 `require_model_ready(model_id)` 防止把夹具/未经验证的映射当正式精确注入。

模型可调用与tokenizer匹配是不同证据。可以先交付可跑CPU实现，不为此停工；Lead继续核实实际counter来源。最终正式C2/C3的token精确结论需该映射与请求边界收据支持，不能用自报的count_exact字段或字符计数替代。

## 交付后独立检查

- 原卡长度不同仍到达共同B；一次抽样未被长度改变；正文和padding可分辨。
- C2空相关两组0；极小B报清楚的配置错误；非ASCII截断没有损坏解码/隐藏前提。
- 非可加counter的包装边界合并被正确重数，最终两组计数相等；不通过重复seed寻找匹配。
- C3没有取C2正文；同池、严格ID/混合来源排除与冻结留出仍成立。
- 审计记录包含真实counter来源、padding量、实际文本与请求收据；test-only计数器不能正式放行。

padding控制了总提示长度，不保证两组有效经验信息量相同；报告保留该局限及padding占比。Verifier不重复实现renderer，只读复核AgentDev实现并运行独立CPU用例。
