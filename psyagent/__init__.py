"""psyagent：面向社会心理健康测度与预警的多智能体系统。

分层设计：
    config / llm      基础设施（零第三方依赖）
    data              数据访问层：读清洗好的特征矩阵
    tools             工具层：Agent 可调用的原子能力（对应论文里的每个计算步骤）
    agents            智能体层：具备工具集与反思能力的决策主体
    bench             评测层：单 Agent / 多 Agent / 加辩论 的消融对比
"""

__version__ = "0.1.0"
