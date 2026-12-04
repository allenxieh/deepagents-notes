# 《Deep Agents 实战》学习笔记｜第 5 章 子 Agent

实验用的模型是 DeepSeek（deepseek-flash，走 OpenAI 兼容接口），环境是 deepagents 0.7.8、langchain 1.4.3。两个实验都用真模型；第一个的搜索工具是假的，按固定内容返回。

第 3 章的卸载、第 4 章的总结，都是信息已经进了主 Agent 的上下文，再想办法挪走、压缩。子 Agent 换了个方向：让子任务的中间过程根本不进主 Agent。这一章我反复栽跟头的地方都是同一类问题：子 Agent 到底拿到了什么、交回了什么、哪些东西是模型转述的。

## 1. 为什么要子 Agent：中间过程不进主 Agent + 省的是主 Agent 的上下文，不是总量

一个子任务要搜 5 次、每次 3000 多 token，主 Agent 自己做，这些调用和结果全进它的消息历史，之后每调用一次模型都要整份重发。卸载只管单条超过约 2 万 token 的结果；总结要等到阈值，而且有损。可主 Agent 其实只要最后那段结论。

委派的过程是这样的：

1. 主 Agent 调 `task` 工具，参数只有两个：`subagent_type`（交给谁）和 `description`（任务描述）。可选的子 Agent 名单写在 `task` 工具的说明里，格式是"- 名字: description"。
2. 框架把 `description` 原样做成子 Agent 的第一条用户消息。子 Agent 启动时，消息历史里只有这一条，主 Agent 的对话一条都看不到。
3. 子 Agent 跑完自己的循环，只把最后一条有文字的回复交回去。
4. 主 Agent 只多了两条消息：自己发出的 `task` 调用，和一条工具结果。

```
主 Agent 自己做：
  [用户任务] [调 search] [结果 3000 token] [调 search] [结果 3000 token] … [回复]
             ↑ 之后每次调用模型都带着这些
委派给子 Agent：
  主 Agent：[用户任务] [调 task(description=…)] [工具结果：结论] [回复]
  子 Agent：[description] [调 search] [结果] … [结论]    ← 跑完就丢
```

隔离的是消息历史和 `todos` 清单。文件是共享的：用默认的 StateBackend 时，发出 `task` 那一刻主 Agent 的文件拷一份给子 Agent，子 Agent 跑完再按路径合并回来。状态里别的自定义字段也会传进去、写回来。

代价有两个。一是子 Agent 只知道 `description` 里写了的东西，任务描述必须自己就能看懂。二是主 Agent 看不到过程，要核实只能看结论和子 Agent 写下的文件。

原文"什么时候用"的表，其实是两类理由：上下文（中间过程很长、主 Agent 只要结论）和专业化（每个子 Agent 单独配提示词、工具、模型）。

**实验**

同一段两轮对话：第 1 轮用户说"接下来的调研，只用 2025 年及之后的资料"；第 2 轮要调研两个框架、每个搜 3 次、原始结果存文件、最后给对比。组 0 主 Agent 自己做；组 1 委派给 researcher。假搜索每次返回 5 条带日期的资料，2023 年 2 条、2025 年 3 条。每组跑 2 次。

```
                     第 2 轮主 Agent 上下文涨了   主 + 子的输入 token 合计
组 0 自己做           +9253、+10609                36005、40441
组 1 委派             +4517、+4136                 139450、69964
```

- 委派省的是主 Agent 的上下文。组 1 那 4000 多里，有一半是主 Agent 拿到结论后又去读了 researcher 存的原始文件：它看不到过程，要核实只能翻文件。
- 整个系统的 token 反而是自己做的 1.7–3.9 倍。子 Agent 也要多次调模型，每次都带一份系统提示词和工具定义。
- 用户第 1 轮那句"只用 2025 年及之后"，researcher 是看不到的。4 次委派里它都出现在了 `description` 里，是主 Agent 的模型自己转述进去的。这次 4/4 都写了，但没有任何机制保证它下次也写。
- 组 0 还有一个细节：主 Agent 把搜索结果存成文件，上下文不但没变小，还跳了一大截。`write_file` 的参数就是全文，那条回复留在历史里，原始资料在历史里变成了两份。这和第 3 章的卸载不一样，卸载是框架把大结果换成路径。

## 2. 字典子 Agent：按"没写时怎样"分三类 + 文件工具总在

用字典定义子 Agent，是"给配置，框架替你造"。字段不用一个个背，按"没写的时候会怎样"分三类：

- 必须写、不继承：`name`、`description`、`system_prompt`。主 Agent 的系统提示词不会传给子 Agent。
- 没写就从主 Agent 拿，写了就整份替换：`tools`、`model`、`permissions`、`interrupt_on`。不合并，写了 `permissions: []` 也算写了，规则就变成 0 条。
- 没写就没有：`middleware`、`skills`、`response_format`。

文件工具不在这三类里：它们来自框架给每个字典子 Agent 装的文件中间件，用的是主 Agent 的 backend，不归 `tools` 管，所以总在。想让子 Agent 不能写文件，在 `tools` 里不给 `write_file` 是没用的，要用权限规则拦，或者在它的 `middleware` 里放一个同名的 `FilesystemMiddleware(tools=["ls", "read_file"])` 把写工具去掉。后一种是第 4 章的同名替换：换上去的实例不带继承来的权限规则，不传 backend 就是一个新的 StateBackend，替换后要实测。

子 Agent 身上没有 `task`，不能再往下委派；主 Agent 加的 `TodoListMiddleware` 也不会跟过去。

## 3. 两个叫 general-purpose 的东西：框架默认造的 + 你写的同名字典

什么子 Agent 都不配，主 Agent 也有 `task`，可选的是一个叫 `general-purpose` 的子 Agent。它是 `create_deep_agent()` 替你造的，和默认中间件一个道理：从主 Agent 拿哪几样，是框架定好的。

- 拿：主 Agent 的 `tools`、`model`、`skills`（原文写的三样），实际还有权限规则、人工审批，以及主 Agent 对默认中间件的同名覆盖（而且是同一个实例）。
- 不拿：主 Agent 的 `system_prompt`（它用框架自带的通用提示词），主 Agent 在 `middleware=[...]` 里新加的中间件（比如 `TodoListMiddleware`），`response_format`。
- 它自带的说明写着和主 Agent 有一样的工具，这句不准：它没有 `task`，也没有 `write_todos`。

想关掉它要做两件事：用 Harness Profile 设 `GeneralPurposeSubagentProfile(enabled=False)`，注册在和你的模型对得上的 key 上；同时不声明别的同步子 Agent。只要还有一个同步子 Agent，`task` 就在。

想改它，就在 `subagents` 里放一个 `name="general-purpose"` 的字典。这时默认那个整个不加了，换上的是你这个，按普通的字典子 Agent 处理：`system_prompt` 要自己写，`tools`、`model` 照常继承，但默认那个替你拿的 `skills`、同名中间件覆盖都没了，profile 里的设置也对它不生效。

这一节我错过一次：问"关掉默认的以后还有没有 `task`"，我把框架默认造的那个和自己写的同名字典当成了一个东西。`enabled=False` 只管框架默认的那个；自己写了同名字典，它就是一个声明的同步子 Agent，`task` 还在。

把三种子 Agent 放在一起比（我按源码核对过）：

```
                     字典子 Agent              默认 general-purpose         CompiledSubAgent
system_prompt        必须写，不继承            框架自带的，不拿主 Agent 的   它图里自己的
model、tools         没写就拿主 Agent 的       主 Agent 的                   它图里自己的
permissions、        没写就继承，写了替换      主 Agent 的                   没有，主 Agent 的规则管不到它
  interrupt_on
skills               只有自己写的              主 Agent 的                   没有
主 Agent 加的中间件  不拿                      只拿同名覆盖，新加的不拿      没有
response_format      只有自己写的              没有                          没有这个字段
文件工具             总有                      总有                          图里装了才有
总结、补缺口         框架装                    框架装                        不装
task、write_todos    没有                      没有                          图里装了才有
```

每次调用 `task` 时传什么，三种是一样的：消息历史不传，只给一条 `description`；`todos` 不传也不传回；文件拷进去、跑完合并回来；别的状态字段传进去、写回来；`config` 里的 `configurable` 也会自动带进子 Agent，第 7 节会用到。

## 4. CompiledSubAgent：框架原样用，什么都不加

如果子任务是一段多步骤、有分支的固定流程，或者手上已经有一张 LangGraph 的图，可以把编好的图包成 CompiledSubAgent：

```python
custom_graph = create_agent(model=model, tools=[statistical_analysis, generate_chart],
                            system_prompt="你是数据分析专家")
data_subagent = CompiledSubAgent(name="data-analyzer",
                                 description="执行复杂的数据分析任务",
                                 runnable=custom_graph)
```

字典子 Agent 是框架替你造，CompiledSubAgent 是你自己造好、框架原样拿去用。框架什么都不给它加：没有文件工具、没有总结和补缺口，主 Agent 的权限规则和人工审批也管不到它。对接方式倒是一样的：收一条 `description`，交回最后一条有文字的回复。所以图的状态里要有 `messages`，跑完的结果里也要有，否则框架取不到结论，报错会让主 Agent 的整次运行失败。

我在这里错过一次：data-collector 写了 `/data/raw.md`，再委派上面这个 data-analyzer 去读，我以为读得到。其实它身上只有 `statistical_analysis`、`generate_chart` 两个工具，根本没有 `read_file`。文件工具不是"子 Agent 都有"，而是框架建字典子 Agent 时装上去的。

怎么选：大多数情况用字典，框架替你装好、能继承；流程要写死成图，或者要复用现成的图，用 CompiledSubAgent，但框架原本替你做的事都要自己在图里配。

## 5. 子 Agent 之间怎么传数据：经主 Agent 转述 + 经文件，以及经文件也会漏的地方

子 Agent 之间没有直接通信的办法，数据只有两条路：

- 经主 Agent 转述：collector 把数据写进回复交回，主 Agent 的模型再把它写进给 analyzer 的 `description`。数据在主 Agent 的历史里有两份，一份是 collector 交回的工具结果，一份是 `task` 调用的参数。而且第二份是模型重新写出来的，不是代码复制的，可能走样。框架把 `description` 交给子 Agent 那一步是原样的。
- 经文件：collector 把数据写进文件，主 Agent 在 `description` 里只写路径，analyzer 自己去读。

还有一条原文没讲、我读源码和实测补上的：主 Agent 可以在同一次回复里发出好几个 `task`，它们并行执行。但它们拿到的是同一时刻主 Agent 文件的拷贝，看不到彼此刚写的文件，和谁先写完无关。analyzer 依赖 collector 的结果，就要等 collector 交回以后，下一次回复再委派。

**实验**

50 条固定的销售明细（1953 字，DeepSeek 里约 1240 token），用户要条数、总销售额、合计最高的地区和一句结论。主 Agent 下有 collector 和 analyzer，analyzer 用 `response_format` 交回结构化结果（第 6 节）。

- 组 A 转述：collector 的工具把明细作为工具结果返回，collector 和主 Agent 的提示词都要求"逐条原样"写出；
- 组 B 文件：collector 的工具由代码把明细写进 `/data/raw.md`，只返回路径和条数，主 Agent 在描述里写路径。

每组跑 2 次，脚本逐站核对明细还剩几条原样。

```
          主 Agent 最后一次请求   明细原样到达 analyzer                     备注
组 A 第 1 次   6508               0/50（编号、金额 50/50 都对）            两处都改了格式
组 A 第 2 次   6023               50/50
组 B 第 1 次   5981               50/50（读的是代码写的文件）              主 Agent 自己读回了原始文件
组 B 第 2 次   4143               50/50（被指向了另一个文件，也读了原文件）collector 另写了一份 csv
```

转述那组，提示词写了"逐条原样"，第 1 次还是改了：collector 给每行编号加了 `**`，主 Agent 又把"销售额""备注："删掉了。

```
工具返回      D01｜西南｜蓝牙耳机｜2025-01｜销售额 8000 元｜备注：新品上市
collector 交回 **D01**｜西南｜蓝牙耳机｜2025-01｜销售额 8000 元｜备注：新品上市
主 Agent 写的  D01｜西南｜蓝牙耳机｜2025-01｜8000 元｜新品上市
```

这次数字没变，结果也对。但能改格式的同一个机制，也能改数字、漏行，框架不检查。我能看出"编号和金额每站都对"，是因为脚本自己做了核对。下游要是按"销售额 N 元"去取字段，这次就已经坏了。

我原以为经文件传就稳了，结果组 B 两次各漏了一处：

- 第 2 次，主 Agent 状态里多了一个 `/data/sales_2025_01-05.csv`，主 Agent 让 analyzer 去分析它，描述里说它"含表头，字段包括……销售额_元"。代码写的文件没有表头，这份多半是 collector 用 `write_file` 另写的，内容是 collector 的模型重写的。经文件传的保证要两件事同时成立：内容由代码写，读的一方读的正是代码写的那个文件。可路径也是模型转述的，collector 有写文件的工具，就能另造一份，主 Agent 再把 analyzer 指过去，保证就断了。这次三个数还是对的，是因为 analyzer 也读了原文件，碰巧而已。
- 第 1 次，analyzer 交回的结果完整也对，主 Agent 还是自己 `read_file` 把原始文件读了一遍，最后一次请求 5981，和转述组差不多，省下的上下文吃回来了。同样配置的第 2 次它就没读，读不读是模型每次自己决定的。

要让这两件事一定不发生，都得用权限规则，不能靠提示词：

```python
collector_spec = {
    "name": "data-collector",
    "description": "取销售数据",
    "system_prompt": "……",
    "tools": [export_sales_data],
    # 内置文件工具一律不许写；自定义的 export_sales_data 不受影响
    "permissions": [FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")],
}
agent = create_deep_agent(
    model=model,
    # 主 Agent 不许读原始数据
    permissions=[FilesystemPermission(operations=["read"], paths=["/data/**"], mode="deny")],
    subagents=[collector_spec, analyzer_spec],   # analyzer_spec 里要写自己的 permissions
)
```

这里有两个坑。一是权限规则只在框架内置的文件工具里检查，自定义工具直接改状态，不受它管。这里正好用得上，反过来也是个安全隐患。二是没写 `permissions` 的子 Agent 会继承主 Agent 的规则：主 Agent 禁读 `/data/**` 以后，analyzer 也读不了，要在 analyzer 的 spec 里写它自己的 `permissions`，把继承来的整个换掉。

## 6. 结构化输出：交答案的工具 + 只管格式 + 失败的三种情况

子 Agent 默认交回一段文字，下游要靠理解文字才能用。`response_format` 让它按固定结构交回 JSON：

```python
class AnalysisReport(BaseModel):
    row_count: int
    total_sales: int
    top_region: str
    summary: str
```

它属于"没写就没有"那一类，不从主 Agent 继承。

**怎么做到的**

直接传结构类时，框架按模型自动选做法：模型的配置标明支持原生结构化输出（或在框架内置的模型名单里）的走 ProviderStrategy，否则走 ToolStrategy。我用的 deepseek-flash 走 ToolStrategy：

- 结构定义变成一个同名的"交答案"工具（这里叫 `AnalysisReport`）；
- 每一步都要求模型必须调用某个工具，任意一个都行，所以 analyzer 第一次调的往往是 `ls`、`read_file`；
- 一调用 `AnalysisReport` 而且参数校验通过，子 Agent 立刻结束，交回的就是这个结果序列化成的 JSON。Pydantic 的序列化是紧凑格式，冒号逗号后没有空格，中文原样。

**只管格式，不管内容**

框架只检查字段在不在、类型对不对。`Field(description="0-1")` 这种说明不是约束，填 1.5 照样通过。`confidence`、`sources` 这类字段都是模型自己填的。

**失败的三种情况**

1. 参数是合法 JSON，但字段或类型不对：默认把错误作为一条工具结果交回给模型（"Error: … Please fix your mistakes."），让它重填。关掉重填（`handle_errors=False`）的话，会直接抛异常，一路传到主 Agent 的 `invoke()` 报错，主 Agent 的模型根本看不到。
2. 参数连合法 JSON 都不是（比如输出被截断）：这次调用算无效调用，不重填，循环直接结束。
3. 模型服务不遵守"必须调工具"，直接回了一段文字。

后两种都没有结构化结果，框架就退回老规则：交回最后一条有文字的 AI 消息，不管这条消息有没有调工具。所以读结果的一方要先判断是不是合法 JSON，再查结构，最后核对内容。

我原来以为 DeepSeek 调工具时消息里通常没有文字，退回时多半是空字符串。实测不是这样：analyzer 调 `AnalysisReport` 的那条回复里，经常同时写了一大段文字，有一次是 2175 字的逐条核对和按地区汇总的计算过程。所以退回时交回的可能是这种文字，也可能是更早的一句"我先读取数据文件。"，一条都没有才是空字符串。反过来，有结构化结果时只交回 JSON，那 2175 字的计算过程主 Agent 是看不到的。

上面那个实验里，analyzer 4 次都调了交答案的工具，都是紧凑 JSON，三个数 4 次全对。全对是这一次的结果，不是保证。数是模型心算的，要一定对，就得给它一个由代码求和、分组的工具，模型只写结论。

## 7. 最佳实践和排查：按委派的三环看

原文的五条最佳实践和三个常见问题，不用背，按委派的过程看，每一条管一环：

```
挑人：主 Agent 看 task 说明里的名单（- 名字: description）和自己的系统提示词，
      决定用不用 task、交给谁、任务描述怎么写
干活：子 Agent 只看得到自己的 system_prompt、工具，和那一条任务描述
交回：最后一条有文字的回复，整段进主 Agent 的上下文
```

- `description` 要具体，写"什么时候用"，不只写"做什么"：它是主 Agent 挑人时唯一能看到的说明。几个子 Agent 的说明太像，就会派错人。
- `system_prompt` 要详细：工具怎么用、交回什么格式、多长，子 Agent 只知道这里写了的。
- 工具要精简、模型按任务选：都是干活那一环的配置。
- 交回要精简：交回的内容整段进主 Agent 的上下文。

三个常见问题也对得上：子 Agent 没被调用、调错了子 Agent，都是挑人那一环，改 `description` 和主 Agent 的系统提示词。0.7.8 不会自动往主 Agent 的提示词里加"什么时候该委派"的指导，全靠这两处。用了子 Agent 上下文还膨胀，是交回那一环。

**排查时拿子 Agent 的输入对照它的输出**

我错过一题：quick-researcher 的说明是"查资料"、提示词是"搜索一次，简短回答"；用户要对比三个框架写报告，主 Agent 派给了它，结果只有三行。我当成了交回的问题。其实 quick-researcher 完全照它的提示词干了活，输入和输出对得上，错在它之前：一个写报告的任务派给了查快速事实的人，要改的是两个子 Agent 的 `description`。输入和输出对得上，问题就在上游（派错了人，或者任务描述漏了要求）；对不上，才是子 Agent 自己干活出了错。

**精简不是越短越好**

L11 的实验里，结论太短、没有出处，主 Agent 就回头去读原始文件。交回的东西要够主 Agent 直接用：要点、原始来源，再加一个字数上限，比如 500 字。原始资料留在文件里，交回路径，需要核实时再读。

**要一定生效的要求，放执行层，由代码传**

这一条我错了两次。用户临时说"只用 2025 年及之后的资料"，写进子 Agent 的提示词，它不一定遵守；靠主 Agent 每次转述进 `description`，也可能漏。要保证拿不到旧资料，得在搜索工具的代码里按日期过滤；日期由代码通过 `config` 或状态字段传进去，不经过模型。父 Agent 的 `configurable` 会自动带进子 Agent，工具通过注入的 `runtime` 参数（`ToolRuntime`，模型看不到这个参数）读出来：

```python
@tool
def search(query: str, runtime: ToolRuntime) -> list[dict]:
    min_year = runtime.config["configurable"]["min_year"]   # 代码传来的，模型改不了
    return [r for r in do_search(query) if r["year"] >= min_year]

agent.invoke({"messages": [...]}, config={"configurable": {"min_year": 2025}})
```

## 8. 第 5 章串起来：子 Agent 只知道传给它的 + 拿到什么看它怎么造的 + 模型转述的都没有保证

第 5 章的细节，我归成三条：

1. **子 Agent 只知道传给它的东西，只交回一段结果。** 任务描述要自包含；子 Agent 之间要传数据，只能经主 Agent 转述或经文件；交回的内容整段进主 Agent 的上下文，太长会膨胀，太短主 Agent 又会回头读文件。
2. **子 Agent 是另一串中间件实例，拿到什么，看它是怎么造的。** 字典子 Agent 按三类字段；默认的 general-purpose 由框架定好拿哪几样；CompiledSubAgent 什么都不加。写了就整份替换，不合并。
3. **模型转述的东西都没有保证。** `description` 里的用户要求、转述的数据、文件路径、交回的数字，这次对了不代表下次对。一定要成立的，放在执行层：工具代码过滤、代码传参、权限规则拦。

拿一个具体场景检查一遍：做一个数据分析流水线，collector 取数，analyzer 出结构化报告，主 Agent 汇总给用户。

- 数据经文件传。collector 用代码把原始数据写进固定路径，它的 spec 里禁止内置写工具，免得另造一份。
- 主 Agent 禁止读原始数据目录，免得把省下的上下文吃回来。analyzer 写自己的 `permissions`，不然继承过来它也读不了。
- analyzer 用 `response_format` 交回字段，数字由代码工具算，模型只写结论。读结果时先判断是不是合法 JSON，再查结构。
- 每个子 Agent 的 `description` 写清"什么时候用"，交回的内容限字数、带出处。
- 用户临时提的筛选条件，由代码放进 `configurable` 传给工具，不靠主 Agent 转述。
