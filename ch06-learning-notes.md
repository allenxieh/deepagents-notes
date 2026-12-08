# 《Deep Agents 实战》学习笔记｜第 6 章 异步子 Agent

实验用的模型是 DeepSeek（deepseek-flash，走 OpenAI 兼容接口），这一章的环境升级到了 deepagents 0.7.10（和原文核对的版本一致）、langchain 1.4.3、langgraph-sdk 0.4.6。异步子 Agent 在 deepagents 里还是预览特性，接口可能会变。实验没装 `langgraph-cli`：子 Agent 跑在一个用 starlette + uvicorn 写的迷你服务上，只实现了 deepagents 用到的 5 个接口；researcher 不调模型，是一张睡 30 秒、再回一份固定报告的图；主 Agent 用真模型。

第 5 章的 `task` 把整个子任务装进一次工具调用：工具结果就是子 Agent 的结论，所以子 Agent 跑多久，主 Agent 这一轮就要等多久，用户在这期间既聊不了别的，也插不进新要求。异步子 Agent 把"派出去"和"取结果"拆成两次工具调用：派出去的那次，服务端把任务建好就返回一个任务 ID，主 Agent 这一轮马上能结束；结论以后再用新的工具调用去取。拆开以后多出三件事要有人管：子任务在哪跑（一个独立于主 Agent 每一轮运行的服务）、任务记录放哪才不会丢（`async_tasks`）、什么时候去取（主 Agent 自己调 `check`，没有谁会通知它）。

这一章我反复栽跟头的是同一类问题：一样东西存在哪、由谁来填、谁去取。主 Agent 的模型调这几个工具时只填一个任务 ID，要查哪次运行、请求发到哪个服务、报告在哪，都是工具按记录和配置自己找的。

## 1. 为什么要异步：同步一次调用装下整个子任务 + 异步拆成派出去和取结果

模型发出的每个工具调用都要拿到结果，主 Agent 才能接着调模型、回复用户。同步和异步的差别，全在这个工具结果里装的是什么：

```
同步 task：
  t0  用户：调研 LangGraph 的多 Agent 架构
  t1  主 Agent 的模型 → task(subagent_type="researcher", description=…)
      ……researcher 跑几分钟；主 Agent 这一轮在等工具结果，用户的新消息只能排队
  t2  工具结果 = researcher 的结论
  t3  主 Agent 再调一次模型，回复用户              ← 这一轮到这里才结束

异步：
  t0  用户：调研 LangGraph 的多 Agent 架构
  t1  主 Agent 的模型 → start_async_task(subagent_type="researcher", description=…)
  t2  工具结果 = 任务 ID（服务端刚建好会话和运行，researcher 才开始跑）
  t3  主 Agent 回复"已派出，任务 ID 是……"         ← 这一轮结束
      ……researcher 在服务端跑；用户可以聊别的，也可以追加要求或取消
  t4  用户：结果出来了吗？
  t5  主 Agent 的模型 → check_async_task(task_id=…)，工具结果里带着结论
```

原文的六维对比表，我觉得真正要记的是下面几条，都能从这一拆推出来：

- 执行模型和并发：第 5 章同一次回复里发几个 `task` 能并行，但主 Agent 要等整批跑完才调下一次模型，并行只缩短了等待，没有去掉等待。异步工具本身也是工具调用，也要等它返回，只是 `start_async_task` 只等"建好"。
- 中途追加、取消：同步时主 Agent 自己在等，没法再发工具调用，只能由跑主 Agent 的程序把整次运行取消；异步时主 Agent 在两轮之间是空闲的，用户一句话就能让它调 `update_async_task`、`cancel_async_task`。
- 状态性：每个异步任务在服务端有自己的会话，追加指令接着同一个会话跑，之前的对话都还在。但"有状态"只对同一个任务 ID 成立，每调一次 `start_async_task` 都是一个新会话，看不到旧任务的历史。
- 取消是请求，不是撤销：子 Agent 已经发出的请求、写出的文件，不会被撤回。

什么时候用哪种，原文的法则是：子任务 5 秒内能完成就用同步；可能跑几分钟以上、而且过程中要和用户互动，才用异步。异步有三样同步不需要的代价：要一个服务；主 Agent 的模型要多做决定（什么时候查、查到"还在跑"怎么回复）；结论要多调一次工具才拿得到。第 6 节的实验让我看清了还有一种情况也该用同步：用户就是要等结果，中途也不打算插话。

## 2. 5 个异步工具：每个只向服务端发一两个请求 + 跑完不通知，结论只能 check 去取

**先把子 Agent 声明出来**

`AsyncSubAgent` 不创建子 Agent，只是一份"去哪个服务、找哪张图"的配置。我实验里写的是：

```python
AsyncSubAgent(
    name="researcher",
    description="后台调研：需要多次搜索、综合整理、耗时较长的调研任务交给它，在后台运行。",
    graph_id="researcher",             # 服务上登记的图名
    url=f"http://127.0.0.1:{port}",    # 迷你服务的地址。写了 url 走 HTTP，不写走 ASGI（第 4 节）
)
```

必填的是 `name`、`description`、`graph_id`，可选的是 `url`、`headers`。没有 `system_prompt`、`tools`、`model`、`permissions`：这些属于子 Agent 自己的图，在服务那边定，主 Agent 的权限规则和人工审批也管不到它。和第 5 章的 CompiledSubAgent 一个道理，只是连"造"都换了地方。放进 `create_deep_agent(subagents=[...])` 以后，框架看字典里有没有 `graph_id`：有就交给 `AsyncSubAgentMiddleware`，不进第 5 章那一组。异步中间件是另加的，主 Agent 照样还有 `task` 和默认的 general-purpose。

几个名字分四层：Agent Protocol 是接口约定（建会话、起运行、查状态、取消）；Agent Server 是实现了这套接口、真正跑任务、存会话和结果的服务；LangSmith Deployment 是把服务部署到云上的平台；LangSmith 追踪只记 trace。开了追踪不等于有了服务。服务端还有两个词：thread 是一个会话，存消息和状态；run 是会话上的一次执行，同一个 thread 上可以先后有好几次。

**5 个工具各做什么**

每个工具做的都是"向服务端发一两个请求，再把结果记进主 Agent 状态里的 `async_tasks`"（第 3 节）。按 0.7.10 源码：

```
start   建一个新 thread；在上面建 run，输入是 description 这一条用户消息
        工具结果：Launched async subagent. task_id: <ID>
        记录：新增一条，任务 ID 就是 thread ID，记下 run ID，状态 running
check   拿记录里的 run ID 去服务端查状态；是 success 就接着读这个 thread，取最后一条消息
        工具结果：一段 JSON，有 status、thread_id；成功多一个 result，出错多一个 error
        记录：状态改成查到的
update  在同一个 thread 上建一个新 run，输入是 message，策略是 interrupt（打断正在跑的那次）
        工具结果：Updated async subagent. task_id: <ID>
        记录：任务 ID 不变，run ID 换成新的，状态改回 running
cancel  请求服务端取消记录里那个 run，不等它真停下
        工具结果：Cancelled async subagent task: <ID>
        记录：直接写 cancelled
list    对记录里还没结束的任务各查一次；已结束的直接用记录
        工具结果：N tracked task(s): 加每个任务一行（ID、子 Agent 名、状态），没有报告
```

几处要单独记：

- **跑完不通知。** researcher 在服务端跑完，不会往主 Agent 的消息或状态里写任何东西，也不会唤醒它跑一轮。主 Agent 什么时候开始新的一轮，取决于用户什么时候发消息；记录也只在它调这几个工具时才更新，要知道最新状态，得在某一轮里自己调 `check` 或 `list`。所以 researcher 早就跑完了，记录里可能还是 `running`。`start_async_task` 的工具说明也要求模型只在用户问进度或结果时才去查。
- **`check` 一次调用就够。** 要分清"模型调几次工具"和"工具的代码向服务端发几个请求"：查状态、取结论这两步都有，但都在同一次 `check` 里，由代码做完。它每次都拿 run ID 去问服务端，不看记录里的旧状态，所以不用先调 `list` 刷新。`list` 只给状态，拿不到报告。
- **`running` 时只有状态和 thread ID。** 没有进度百分比、做到第几步、还要多久。产品要这些，得自己设计进度字段。
- **`check` 取的是会话里最后一条消息的内容**，和第 5 章 `task` 交回"最后一条有文字的 AI 消息"不一样：最后一条是空文字，拿到的就是空；子 Agent 用了 `response_format` 时不读 `structured_response`，ToolStrategy 下拿到的是一句 "Returning structured response: ..."，不是干净的 JSON；内容也可能是分块的列表。
- **`update` 接着同一个会话跑。** 新 run 能看到原任务、之前的回复和新指令。任务已经 `success` 了也能 `update`，等于在同一个会话里接着问。
- **`cancel` 后显示 `cancelled`，不代表服务端已经停了。** 取消在服务端是异步生效的，`list` 对 `cancelled` 也不再去查，要确认得用 `check`。用假服务端模拟时还看到一个坑：`check` 以后，记录里的 `cancelled` 会被服务端的状态（被取消的运行是 `interrupted`）覆盖，之后 `list_async_tasks(status_filter="cancelled")` 就筛不出它了。
- **子 Agent 只收到一条用户消息。** 第 5 章的 `task` 会把主 Agent 的 `files` 拷给子 Agent、跑完合并回来；`start_async_task` 只传 `description`，文件不过去，子 Agent 写的文件也不回来。要共享数据，得靠子 Agent 那边自己能访问的存储。

## 3. 任务记录：run_id 只在 async_tasks 里 + 记录只属于主 Agent 的一个 thread

主 Agent 派出去的每个任务，在它状态里的 `async_tasks` 有一条记录，按任务 ID 做键，8 个字段：`task_id`、`agent_name`、`thread_id`（和 `task_id` 相同）、`run_id`（当前这次运行，`update` 后会换）、`status`（最近一次知道的状态）、`created_at`、`last_checked_at`、`last_updated_at`。合并时按任务 ID 覆盖、只增不删，所以 `list` 会列出这段对话里派过的所有任务。

任务 ID 明明已经写在 `start` 的工具结果里了，为什么还要另存一份？原文的理由是上下文压缩：ID 只在某条工具消息里，压缩以后主 Agent 就忘了派出去的任务。这个理由在 0.7.10 里要打个折扣：总结中间件不删 `state["messages"]`，只是调模型时把旧消息换成摘要。压缩后模型看不到那条带 ID 的消息了，但 `async_tasks` 还在，调 `list` 就能找回来。

更直接的理由是：工具要用的东西，消息里根本没有。`check`、`cancel` 操作的是某一次 run，可 `run_id` 从来不出现在主 Agent 的消息里：`start`、`update` 的工具结果只有任务 ID，模型填的参数里也没有，`update` 之后它还会换。`agent_name` 倒是出现过一次，就是模型调 `start` 时自己填的 `subagent_type`，可后面几个工具只收任务 ID。记录把这些按任务 ID 放在一起，工具一查就有。一次 `check` 背后是这样一条链：

```
模型填的：task_id
   ↓ 在当前 thread 的 async_tasks 里按键找（只去掉首尾空格，必须一字不差）
记录：agent_name、run_id
   ↓ agent_name → 开发者写在 AsyncSubAgent 里的 url，决定请求发到哪个服务
   ↓ run_id     → 去那个服务查这一次运行
服务端：researcher 的会话（thread ID 就是 task_id），报告是最后一条消息
```

`url` 是开发者建 Agent 时写进配置的，模型看不到也不填。换了部署方式，模型调工具的写法一点不变。

**记录只属于一个 thread**

记录在主 Agent 这一个 thread 的状态里，不是全局的任务目录。应用里点一次"新对话"就是一个新 thread，那里的 `async_tasks` 是空的：`list` 一个任务都列不出来；用户把完整的任务 ID 发过来，`check` 照样返回 `No tracked task found`。它在当前 thread 的记录里找不到就直接返回了，根本没去问服务端，连该问哪个服务都不知道。所以这句结果说明不了任务结束没有、被没被清理。

三个 thread 各存什么，要分清：

```
主 Agent 的 thread A（原来的对话）   消息历史 + async_tasks（这个任务的记录：ID、agent_name、run_id、状态，没有报告正文）
主 Agent 的 thread B（新对话）       消息历史 + async_tasks（空）
researcher 的 thread（在服务端）     description、追加的要求、报告（最后一条消息）
```

报告一直在服务端 researcher 的会话里，没丢。用户要拿到它，回原来那个对话去问。想跨对话找任务，得自己另做，比如把任务记录存到按用户分的地方，或者开发者直接用 SDK 拿 thread ID 去服务端读。另外，主 Agent 的状态要能保存和恢复（配 checkpointer），进程重启后记录才找得回来。

原文的总结我很认同：会被压缩、截断的放消息历史，必须一直在的放进状态里的专门字段。和第 3 章的 `files`、第 4 章的 `todos` 是同一个思路。

## 4. 传输和拓扑：写不写 url 决定请求怎么送 + 拓扑是每个子 Agent 各自选的结果

5 个工具都用 LangGraph SDK 向 Agent Server 发请求。走哪种传输，只看 `AsyncSubAgent` 写没写 `url`：

```
HTTP 传输（写了 url）：SDK → 网络 → Uvicorn → Agent Server 应用
ASGI 传输（没写 url）：SDK → 进程内 ASGI 适配器 → Agent Server 应用
```

ASGI 是 Python Web 服务器和应用之间交接请求的约定。"ASGI 传输"是说 SDK 不经网络，在同一个进程里直接把请求交给 Agent Server 应用，请求本身还是同一套 HTTP 接口。由此推出几件事：

- 没写 `url`，请求只会送到主 Agent 所在的那个服务，`graph_id` 也只在这个服务里找。所以子 Agent 必须和主 Agent 登记在同一份 `langgraph.json` 里。
- 主 Agent 要用 `ainvoke` 这类异步入口跑。用同步的 `invoke`、又没写 `url`，会报错，被 `start_async_task` 接住，变成一句 `Failed to launch async subagent ...` 的工具结果，主 Agent 的运行不会失败。在 `langgraph dev` 里服务端本来就用异步方式跑图，照原文的本地例子做不用操心这一点。我的项目没装 `langgraph-api`，普通脚本里不写 `url` 是跑不起来的，所以实验写了 `url`，主 Agent 用同步的 `invoke` 也没问题。
- "不走网络"只指 SDK 到服务这一段，调模型照样走网络。
- 写了 `url`，`graph_id` 就到 `url` 指向的那个服务里找。鉴权的 Key 从环境变量读，顺序是 `LANGGRAPH_API_KEY`、`LANGSMITH_API_KEY`、`LANGCHAIN_API_KEY`（原文只提了前两个），放进 `x-api-key` 头。自托管服务的其他鉴权放 `headers`，但 `x-api-key` 是 SDK 保留的，写进 `headers` 会报错。

容易误会的一点：ASGI 不等于"子 Agent 在主 Agent 这次运行里直接跑"，那就退回第 5 章了。两种传输下，建会话、执行、存结果都是服务端做的，`start` 同样是建好就返回；换传输，工具结果和 `check` 的参数都不变，变的只有请求怎么送、送到哪个服务。

原文的本地例子有两层：客户端用 SDK 经 HTTP 给主 Agent 发消息；主 Agent 没写 `url`，经 ASGI 派活给 researcher。两张图登记在同一份 `langgraph.json` 里，用 `langgraph dev --n-jobs-per-worker 4` 启动。

**拓扑**

拓扑不是一个单独的配置项，而是每个 `AsyncSubAgent` 写不写 `url` 合起来的结果：

- 单部署：都不写 `url`，主 Agent 和子 Agent 在一个服务里，全走 ASGI。一个服务好运维，是大多数项目的起点。
- 拆分部署：都写 `url`，子 Agent 在别的服务。
- 混合：有的写有的不写，同一个主 Agent 同时用两种传输。

什么时候拆出去：子 Agent 要单独扩缩容、要不一样的资源（GPU、大内存）、由另一个团队维护和发布。举个例子：researcher 和主 Agent 登记在服务 A，做法务审查的 reviewer 由另一个团队放在服务 B。两个都不写 `url` 的话，reviewer 的请求也送到 A，A 里没有这张图，任务起不来。改法是只给 reviewer 加上服务 B 的 `url`：`graph_id` 不用改（写了 `url` 就到 B 里找），A 的 `langgraph.json` 也不用加它。改完 researcher 走 ASGI、reviewer 走 HTTP，就是混合。

## 5. 排查：问题 1–3 出在模型怎么用工具 + 问题 4 出在服务端 + 规则写在哪都只是文字

原文的四个常见问题，按出在哪一层分。

**模型怎么用这 5 个工具**

- 问题 1，刚派出去就反复查。主 Agent 调完 `start` 紧接着一遍遍 `check`，不回复用户，这一轮就一直不结束，用户照样插不进话，还多花了每次查询的模型调用。异步退化成了"假同步"。
- 问题 2，拿历史里的旧状态回答。对话里的工具结果是当时的状态，服务端早变了，主 Agent 不会被通知。`async_tasks` 也只是"上次知道的状态"。`list` 对没结束的任务会重新去查，但它的 `status_filter` 是按记录里的旧状态筛的：记录还是 `running`、其实已经跑完的任务，用 `status_filter="success"` 筛不出来。
- 问题 3，任务 ID 被截断或改写。工具拿 `task_id` 去 `async_tasks` 里按键找，只去首尾空格，其余必须一字不差，找不到就返回 `No tracked task found`。这句和第 3 节"换了对话"返回的是同一句，区分要看传进去的 ID 和 `start` 返回的是不是一字不差、`list` 是不是空的。

这三条框架都写了规则。原文说写在系统提示词里，0.7.10 实际写在工具说明里：`start` 的说明要求报出 ID 就停下、用户问了才查；`check`、`list` 的说明写着对话里早先的状态都是过时的；`task_id` 的参数说明要求原样传。源码注释交代了原因：这些说明和工具自己的说明重复，默认不往系统提示里加。两处都会进模型的请求，所以原文的解法照样成立：模型不听，就在主 Agent 自己的 `system_prompt` 里再写一遍，比如"派出去以后把任务 ID 告诉用户就结束这一轮，用户问进度或结果时再 `check`""回答进度前必须先调 `check` 或 `list`""始终用完整的 task_id"，还不行就换更听话的模型。

改的是主 Agent 的 `system_prompt`，不是子 Agent 的 `description`。`description` 以"- researcher: ……"的格式拼进 `start` 的工具说明，是给主 Agent 挑人用的；反复查是派出去以后主 Agent 自己的做法，和挑谁无关。而且有好几个子 Agent 时，一个 `description` 只管它自己那一行。

但不管写在工具说明还是 `system_prompt`，都只是给模型看的文字。代码里没有任何地方拦"刚 start 就 check"，只有 `recursion_limit`（一句话里最多走多少步）这个上限。第 6 节的组 3 就是例子。真要保证，只能自己在代码里拦，比如写个中间件，框架没有自带。

**服务端：名额和部署**

问题 4，启动后迟迟没进展。服务端每一次正在跑的运行占一个 worker 名额，主 Agent 自己这一轮也算一次运行，所以 1 个主 Agent 同时跑 3 个子 Agent，至少要 4 个名额，不够就排队。本地用 `langgraph dev --n-jobs-per-worker 10` 开大。原文说名额满时 `start` 会卡住；可按源码，`start` 只发建会话、建运行两个请求，不等运行开始执行。用假服务端模拟只有 1 个名额、一次派 2 个任务：`start` 照样马上返回，服务端一个 `running`、一个 `pending`（排队），而主 Agent 的记录在派出时一律写 `running`，要查一次才看得到 `pending`。所以名额满更可能表现为"拿到了 ID，`check` 一直是 `pending`"。真实的 langgraph-api 是什么表现，我没验证。

原文的部署排查清单，按出在哪一层看就好记：

```
配置          start 报找不到 Agent          graph_id 和 langgraph.json 的登记名是否一字不差（大小写、下划线）
传输和鉴权    远程子 Agent 调用失败         url、headers、环境变量里的 Key
服务兼容      本地能跑，拆到远程就失败      先用 SDK 直接对远程服务建 thread、run，再接回 AsyncSubAgent
服务端执行    任务一直 running              名额够不够；外部工具有没有超时；是不是卡在很长的工具调用里
              cancel 后状态没马上变         取消是异步生效的，用 check 再查；也撤不回已经做出去的事
主 Agent 状态 找不到之前的任务              有没有配 checkpointer；是不是换了对话（thread）
追踪          两边 trace 对不上             子 Agent 的运行是另一条 trace，按 thread ID（就是任务 ID）对上
```

还有两条最佳实践。`description` 要写清"做什么、什么时候用"，和第 5 章挑人那一环一样；异步还应该写上这个活通常要跑多久，主 Agent 才好判断该用同时存在的 `task` 还是异步（这一点原文没讲）。追踪时按 thread ID 找：`update` 后 run ID 会换，thread ID 不变，按 thread ID 才找得全。

## 6. 实验：派出去马上返回 + 换对话就找不到 + 要求"拿到结果再回复"

一个脚本，三组。迷你服务只实现建会话、建运行、查运行、取消运行、读会话 5 个接口，不是完整的 Agent Server，所以演示不了 ASGI，也演示不了真实的排队。researcher 每次运行睡 30 秒，回一份固定的简短报告，开头写"本会话共收到 N 条要求"；会话里有提到 CrewAI 的要求，末尾多一段和 CrewAI 的对比。主 Agent 关掉了默认的 general-purpose（这样就没有同步的 `task`），配了 checkpointer。每一句记下用时、调了几次模型和哪些工具、工具结果、回复、`async_tasks`，再由脚本绕过主 Agent，直接看迷你服务上每次运行的状态。

- 组 1「正常用」：`system_prompt` 只写"你是用户的助手，用中文简洁回答"，没有任何异步规则。thread A 里连发 5 句：T1 派任务，T2 趁它在跑问 list 和 tuple 的区别，T3 问进展，T4 追加"加上和 CrewAI 的对比"，脚本等 researcher 跑完，T5 问结果。
- 组 2「换对话」：同一个主 Agent 新开 thread B，T6 不给 ID，问上一个对话的调研；T7 给出完整的任务 ID。
- 组 3「拿到结果再回复」：另一个主 Agent，`system_prompt` 多一句"用户要的是调研结果本身：派出调研任务以后，拿到结果再回复用户"。thread C 里的 T8 和 T1 一字不差，`recursion_limit` 设成 200。

**组 1**

```
             发出   用时   调模型  主 Agent 调的工具         服务端上的运行（脚本直接看）
T1 派任务    0.2s   3.8s   2 次    start                     fda3002d 第 2.7s 建好，running
T2 问别的    4.0s   1.5s   1 次    不调工具                  fda3002d running
T3 问进展    5.5s   2.4s   2 次    check 查到 running        fda3002d running
T4 追加要求  7.9s   4.0s   2 次    update                    fda3002d 第 10.7s 变 interrupted，同一刻建 dc15ff79
（脚本不经过主 Agent，直接等迷你服务上的运行跑完）
T5 问结果    40.9s  4.7s   2 次    check 查到 success        dc15ff79 第 40.7s 已 success
```

```
每句结束时主 Agent 的 async_tasks（ID 只看前 8 位）
T1、T2、T3  eee17cb5：researcher，运行 fda3002d，running
T4          eee17cb5：researcher，运行 dc15ff79，running    ← 任务 ID 不变，运行 ID 换了
T5          eee17cb5：researcher，运行 dc15ff79，success

thread A 最后 18 条消息（正文和工具调用参数都算）
任务 ID eee17cb5   出现 9 次
运行 ID fda3002d   出现 0 次
运行 ID dc15ff79   出现 0 次
```

- 派出去马上返回。模型第 2.6 秒发出 `start`，服务端第 2.7 秒就建好了运行；T1 一共 3.8 秒、2 次模型（发出 start、回复），researcher 却要 30 秒。T2 照常回答，不碰异步工具。T3 的 `check` 查到 `running`，工具结果里只有状态和 thread ID。
- `update` 在同一个会话上起新运行。T4 之后任务 ID 还是 eee17cb5，记录里的运行 ID 从 fda3002d 换成了 dc15ff79；服务端上旧运行第 10.7 秒变成 `interrupted`，新运行同一时刻建好。researcher 会话里的消息从 1 条（T1 的描述）到 2 条（加上 T4 的要求）再到 3 条（报告）。T5 拿到的报告写着"本会话共收到 2 条要求"，结尾有 CrewAI 对比：新运行看到了整个会话。
- `check` 一次就带回报告。T5 只调了 1 次 `check`，工具结果直接是 `success` 加 `result`。
- 运行 ID 不在消息里，只在 `async_tasks` 里。
- 这些都和按机制推出来的一致。这个脚本早先还跑过 4 次，组 1 每次都是这个走向：T1 都是 4–6 秒、2 次模型，T3 都是 `running`，T4 之后旧运行都是 `interrupted`，运行 ID 在消息里都是 0 次。

还有一个和异步机制无关、却很像第 5 章的现象：用户只说了一句"调研 LangGraph 的多 Agent 架构有哪些做法"，主 Agent 写进 `description` 的却是一份 6 条的详细提纲。T5 拿到报告后，它说结果是"精简版"、没给"CrewAI 对照表"。报告里其实有 CrewAI 对比，只是一句话。它是拿自己转述出来的提纲去比的。

**组 2**

```
T6 不给 ID    list_async_tasks  → No async subagent tasks tracked.
              又调 ls、glob     → 文件里也没有
T7 给完整 ID  check_async_task  → No tracked task found for task_id: 'eee17cb5-4773-4963-bdb3-11cc8816e35c'
```

thread B 的 `async_tasks` 是空的。T7 给的 ID 和 T1 返回的一字不差，T6 的 `list` 也是空的，所以不是 ID 被截断，是换了 thread。主 Agent 回复时猜了两个原因："属于上一个会话，当前会话访问不到"和"早已结束并被清理"。前一个对，任务记录在 thread A。后一个只对一半：任务确实第 40.7 秒就 `success` 了，但没有被清理，服务端的会话还在；而且 `check` 在本 thread 的记录里找不到就返回了，没问过迷你服务，从这句结果里本来就判断不出结束没有。T6 它还去文件里找，也没有：异步子 Agent 的结果本来就不经过主 Agent 的文件。

**组 3**

```
T8 用时 8.9s，调 4 次模型（researcher 要跑 30 秒）
  第 57.8s  start_async_task  → task_id 4e0bc0c8-531e-4f94-9d7c-f0235163dd13
  第 58.8s  check_async_task  → running
  第 61.1s  check_async_task  → running
  第 62.6s  不调工具，回复"已在后台派出调研任务，目前还在运行中"，附上任务 ID
```

结果卡在两条规则中间：工具说明要它报出 ID 就停下，它派完马上查了 2 次；`system_prompt` 要它拿到结果再回复，它没拿到就回复了进度。两条各违反一半，也没有任何代码拦它。

这个脚本早先跑过的 4 次，主 Agent 的模型和 `system_prompt` 都一样；其中 3 次 researcher 只睡 20 秒，T8 那句话里没有"在后台"三个字，报告的文字也和现在不同。连这次一共 5 次：

```
                             check 次数     这一句用时     拿到报告没有
researcher 睡 20 秒，3 次    32、29、24     57–67s         都拿到；拿到第一份报告后都自己 update 重派了一次，查到 success 才回复
researcher 睡 30 秒，2 次    19、2          30.3s、8.9s    都没拿到，先回复进度
```

只看条件完全相同、都睡 30 秒的两次，也是一次查 19 次、一次查 2 次。

**我从实验里确认的**

- 换了对话就找不到任务，是因为工具只在当前 thread 的记录里找。`No tracked task found` 说明不了服务端的任何情况，报告还在子 Agent 的会话里。
- 一句话里查几次、什么时候停，是主 Agent 的模型每次调用时自己定的。工具说明和 `system_prompt` 都只是文字：主 Agent 的配置不变，查询从 2 次到 32 次不等，可能拿到结果，也可能拿不到。
- 用户要等结果、中途也不插话时，该用同步 `task`。`task` 这次工具调用本身就要等 researcher 跑完才返回，工具结果就是报告，主 Agent 一般调 2 次模型（派出、回复），一定拿得到。异步再加一句"拿到结果再回复"，就是假同步：用户照样在等，主 Agent 查几次不定，还可能停在拿到之前。异步"不用等、能接着聊"的好处，只有用户真要接着聊时才用得上。

## 7. 第 6 章串起来：在哪跑 + 记录放哪 + 什么时候取

开头说拆开以后多出三件事，第 6 章的细节都能归到这三件事上：

1. **子任务在服务端跑，主 Agent 这边只有一份配置。** `AsyncSubAgent` 只写去哪个服务、找哪张图；子 Agent 的提示词、工具、模型都在服务那边，主 Agent 的配置管不到它，文件也不互通。写不写 `url` 只决定请求怎么送到服务，不改变"建好就返回、在服务端单独跑"这件事。拓扑是每个子 Agent 各自选的结果。
2. **工具要用的东西在 `async_tasks` 里，而且只在当前 thread 里。** 模型只填任务 ID；`run_id`、`agent_name` 和由它找到的 `url`，都是工具从记录和配置里查出来的。换一个对话，记录就没了，报告却还在服务端子 Agent 的会话里。
3. **什么时候去取，全靠主 Agent 的模型自己决定。** 跑完不通知，结论只能 `check` 取；查不查、查几次、什么时候停，框架只用文字提醒，代码不拦。所以异步只在用户真要接着聊的时候才划算；用户要等结果，就用同步 `task`。
