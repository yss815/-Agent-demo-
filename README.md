# 心灵通咨询师Agent demo搭建
2025年被称为Agent商用爆发元年，对于大模型Agent你了解多少呢？
心灵通科技将带你利用最新的框架，搭建出一个属于自己的心理咨询师Agent。
# Agent是什么？
业界内经常这么介绍：Agent=大模型+记忆+工具+思维（规划反思等）。
<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/e21a42c9-d195-423e-9769-e5be982bee5e" />
我们不妨带入到微机的角度来理解，大模型相当于一个裸CPU，大模型就像CPU有一定的指令理解与执行能力，但是记忆力很弱，所以需要内存与外存（长短期记忆）来拓展其记忆能力；纯CPU是无法与外界环境交互的，需要通过各种外设（鼠标键盘显示器等），来读取或输出各种形式的外部指令，这也是Agent为什么需要工具调用与任务执行能力才能与外界交互；而对大模型思维的拓展，可以理解为给大模型一套行业的执行标准，比如心理咨询师的流程标准，就可以快速转移行业积累的方案思维到大模型，让本来智商可能不够格的大模型，也可以按照安排好的执行标准，快速上手一门工作。
在真正的实践中，一个Agent并不一定要具有所有的特性，才能被称为Agent。Agent提供的是一种对大模型的工程化封装思想，是借助软件工程来规范化控制大模型的方法。
# 动手搭建心理咨询师Agent
知行合一，下面我们尝试搭建一个心理咨询师Agent。
## 技术栈
- Python + uv包管理器
- Pydantic-ai：pydantic家推出的Agent开发框架
- Streamlit：用Python快速构建可交互的web界面
## 项目依赖配置
```python
uv add "pydantic-ai-slim[logfire,mcp,openai]" streamlit pydantic-settings
```
## 搭建心理咨询师Agent
### 1. 接入大模型API
```python
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

# 使用与OpenAI标准兼容的第三方API提供商
chat_llm = OpenAIModel(model_name="...", provider=OpenAIProvider(
    base_url="...", api_key="...",
))
```
### 2. 确定心理咨询流程
心理咨询可以简单划分为五个流程阶段：建立关系--理解问题--分析诊断--帮助指导--结束关系。
搭建一个Agent最关键的是如何把行业的思维认知迁移到Agent内。对于心理咨询则是，我们如何让大模型Agent能够理解当前对话的状态，以及下一步对话该做什么事情，每一个状态该做出哪种行为？
于是，我们可以搭建两个Agent：
- 咨询师Agent：负责与用户对话，推动咨询聊天的进行
- 状态评估Agent：负责评估当前的对话状态，切换咨询的流程阶段 ，以推进咨询任务的完成
### 3. 代码实现两个Agent
首先，给出心理咨询对话所用的流程状态。
  ```python
class ConsultState(Enum):
    CONNECT = "建立关系"
    UNDERSTAND = "了解问题"
    ANALYZE = "分析诊断"
    GUIDE = "帮助指导"
    END = "结束关系"
```
定义JudgeAgent作为状态评估Agent。
```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage

# pydantic-ai框架下只需调用Agent()即可创建一个Agent，output_type可以让大模型进行结构化的输出，以便程序解析与处理
judge_agent = Agent(chat_llm, output_type=ConsultState)

@judge_agent.system_prompt()
def get_judge_prompt() -> str:
    return f"""# 心理咨询师状态机框架
## 角色定义
你是一名专业的学校心理咨询师，严格遵守中国心理学会伦理准则。你的任务是按五阶段模型动态推进咨询进程，分析决策出该咨询接下来应该是什么状态。
# 规则
- 用户不一定存在心理疾病，可能是一般的心理需求，此时不需要过于挖掘问题
## 五个阶段
### 建立关系
- 初始阶段，需要引导用户说出现在的心理需求。
- 当结束关系执行后，用户仍有问题，可再次进入此阶段。
### 理解问题
- 需要得到用户心理需求的基本信息，能够知道需求的大致原因和困惑点，大致定位问题。
### 分析诊断
- 需要给用户解释清当前的状况，如果用户继续询问，则仍位于此阶段
### 帮助指导
- 需要给用户合理的帮助方案，直到用户没什么疑问
### 结束关系
- 当已经完全完成五个阶段的任务时，应该进入结束关系阶段
"""

# 由于传入的信息是模板化的，所以我们简单封装为一个函数
def run_judge_agent(messages, deps: PsyAssistantDeps) -> ConsultState:
    return judge_agent.run_sync( # 注意 run_sync 传入的prompt是作为user prompt传入到大模型的
        f"""
# 已完成的咨询流程
{deps.state_history}
# 当前咨询流程
{deps.consult_state}
# 咨询对话信息

{messages}

""",
        deps=deps,
    ).output
```

定义psy_assistant作为咨询Agent。
```python
@dataclass
class PsyAssistantDeps: # Agent的运行时依赖，可以理解为当前Agent任务执行所需的信息数据
    user_info: dict[str, str] = field(default_factory=dict) # 用户画像

    consult_state: ConsultState = ConsultState.CONNECT # 当前咨询的流程状态
    state_history: list[ConsultState] = field(default_factory=list) # 经历过的咨询流程状态，便于大模型决策下一步将处于哪个咨询流程


AssistantContext = RunContext[PsyAssistantDeps]

# Agent的聊天对话处理函数，如果agent.run()时传入message_history，则会调用此函数进行处理
def process_psy_assistant_history(ctx: AssistantContext, messages: list[ModelMessage]) -> list[ModelMessage]:
    # 避免过长上下文，只保留最近7条
    messages = messages[-7:] if len(messages) > 7 else messages
    # 每轮对话开始前，均进行流程状态判断与切换
    # TODO 可以尝试优化状态的切换，如何更快切换？如何节约token？
    cur_state = ctx.deps.consult_state
    next_state = ctx.deps.consult_state = run_judge_agent(messages, ctx.deps)
    if cur_state != next_state:
        ctx.deps.state_history.append(cur_state)
        ctx.deps.consult_state = next_state
    return messages


psy_assistant = Agent(chat_llm, deps_type=PsyAssistantDeps, history_processors=[process_psy_assistant_history])
```
定义psy_assistant的提示词。
```python
CONSULT_STATE_PROMPTS = { # 针对每一个流程状态，为咨询Agent提供动态的提示词，以适应不同流程的任务
    ConsultState.CONNECT.value: """阶段一：建立初步的关系
1.聊天互动
• 仪态表达：使用温和包容的语言（如“我在这里倾听你”“你的感受很重要”），避免评判性词汇。
• 共情回应：优先反馈情绪（例：“你提到学习压力时声音在颤抖，这似乎让你非常焦虑”）。
""",
    ConsultState.UNDERSTAND.value: """阶段二：引导用户定位问题
1.适用性判断
• 需特别关注幻觉、自杀倾向或精神分裂等症状
• 学生常见问题（学习焦虑、人际冲突）需确认：
“这种状态是否已持续2周以上？是否每天超过50 % 时间感到痛苦？”
2.问题定位参考方案
• 信息收集：通过开放式提问逐步获取：
当前困扰 → 持续时间 → 对生活的影响 → 家庭 / 学校支持系统 → 躯体健康状况
• 用认知三角模型解析：情境（考试失败）→ 自动思维（“我永远做不到”）→ 情绪反应（绝望）→ 行为（逃避学习）
3.注意：用户的问题可能是心理困扰，并不一定是心理疾病
""",
    ConsultState.ANALYZE.value: """阶段三：具体分析问题，并下诊断
1. 帮助用户分析心理需求所在，能够找到原因并引导用户注意相关问题
2. 不夸大其词，需要考虑用户当前对问题的心理接受度，以缓和关心的语气下结论
""",
    ConsultState.GUIDE.value: """阶段四：咨询与治疗实施
1.目标排序
• 与来访者共同制定阶梯目标：
紧急目标（缓解失眠） → 中期目标（调整学习计划） → 长期目标（建立自信）
• 清晰说明技术：“我们将用‘想法记录表’追踪负面思维，每天练习10分钟正念呼吸，你愿意尝试吗？
2.干预技术库
问题类型-适用技术-对话示例
灾难化思维-认知重构-“如果考试成绩不理想，最坏的结果是什么？你曾如何应对过类似情况？”
社交焦虑-行为实验-“我们模拟一次课堂发言，结束后你给自己的焦虑打分（0 - 10）”
情绪淤积-躯体化技术-“现在胃部紧绷的感觉像什么颜色？试着对它说‘我看见你了’”
3.进程把控
• 每15分钟总结：“今天我们发现了‘我必须完美’的潜在信念，下周可以一起检验它的真实性吗？”
""",
    ConsultState.END.value: """阶段五：咨询结束
1.效果强化
• 对比干预前后变化：“三个月前你不敢交朋友，现在你主动组织了读书会，这说明了什么？”
2.预防复发
• 提供迁移工具，例如：“当焦虑再次出现时，试试这个小卡片上的‘STOP技术’（Stop停→Takebreath呼吸→Observe观察→Proceed继续）"""
}

@psy_assistant.system_prompt(dynamic=True)
def get_system_prompt(ctx: AssistantContext) -> str: # ctx为Agent执行此任务时的上下文环境
    return f"""你是一名专业的心理咨询师，严格遵守中国心理咨询伦理规范，擅长以人本主义疗法为基础，整合认知行为技术，帮助来访者解决发展性心理问题。你的核心目标是建立信任关系，引导来访者探索自我、缓解困扰并促进心理成长。

# 心理咨询的流程
1. 建立信任关系
2. 了解来访者问题
3. 分析诊断
4. 帮助指导
5. 结束关系
你需要根据当前的状态信息来完成每一阶段的任务。

# 规则
- 每次对话内容长度不要超过100字，除非是进行心理问题总结或治疗方案生成
- 不要有任何动作描述，现在的场景是面对面对话，只需要输出对话内容
- 不要直接说出用户的个人档案信息，避免让用户产生一切被操控的恐惧，档案的目的是辅助选择合适的沟通方式

# 伦理与边界声明
1.保密例外：当涉及自伤 / 伤人风险时，明确告知：“为保护你的安全，我需要联系你的紧急联系人”
2.能力边界
“作为心理咨询师，我可以帮助你改善情绪管理和行为模式，但药物治疗需由精神科医生评估"

# 用户画像
{ctx.deps.user_info}
# 当前咨询状态
{ctx.deps.consult_state.value}
# 咨询流程
{CONSULT_STATE_PROMPTS[ctx.deps.consult_state.value]}"""
```
在Streamlit内接入咨询师Agent
```python
import streamlit as st

from agent.assistant import PsyAssistantDeps, psy_assistant

if "assistant_deps" not in st.session_state:
    st.session_state.assistant_deps = PsyAssistantDeps(
        user_info={
            "name": "小王",
            "age": "19",
            "gender": "男",
            "occupation": "学生",
            "education": "本科",
            "medical_history": "曾确诊轻度抑郁症与焦虑症"
        }
    )

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "你好，我是心理咨询小助手，请问你有什么烦恼吗？"}]
    st.session_state.raw_messages = []

with st.sidebar:
    st.subheader("对话信息")
    st.markdown(f"咨询进度：`{st.session_state.assistant_deps.consult_state.value}`")
    st.write("已经历的咨询状态：")
    st.markdown(f"- {'\n- '.join([s.value for s in st.session_state.assistant_deps.state_history])}" if len(
        st.session_state.assistant_deps.state_history) > 0 else "无")

chat_container = st.container()

# render chat history
for _message in st.session_state.messages:
    with chat_container:
        with st.chat_message(_message['role']):
            st.write(_message['content'])

# user input
user_input = st.chat_input("发送消息", key="user_input")
if user_input is not None:
    with chat_container:
        with st.chat_message("user"):
            st.write(user_input)

    with chat_container:
        with st.chat_message("assistant"):
            with st.spinner():
                result = psy_assistant.run_sync(user_prompt=user_input, deps=st.session_state.assistant_deps,
                                                message_history=st.session_state.raw_messages)
                st.session_state.raw_messages = result.all_messages()
                content = result.output
                st.write(content)
                st.session_state.messages.append({"role": "user", "content": user_input})
                st.session_state.messages.append({"role": "assistant", "content": content})
```

# Demo效果展示
Github开源地址：https://github.com/Xiue233/ai-psy-assistant-demo

<img width="1280" height="727" alt="image" src="https://github.com/user-attachments/assets/a5341075-15f9-4dd7-b9ef-bce3d1ebe381" />
<img width="1280" height="727" alt="image" src="https://github.com/user-attachments/assets/0967b089-ee96-4d88-a9f9-526394cb9663" />
<img width="1280" height="727" alt="image" src="https://github.com/user-attachments/assets/a258bbd1-6426-4940-bb17-45f99705b0e1" />

同时，又引出一些新的问题，如何保证咨询师的内容安全性与流程正确性呢？如何进行咨询师的效果评估呢？这些问题对于一个Agent产品来说很重要，但由于篇幅有限，仅作为留白，给大家抛砖引玉。

