# 情感分析样例

以下三条是虚构文本，可以直接调用本地规则函数：

```python
from psyagent.sentiment import classify

for text in ("处理得当", "令人失望", "今天发布通报"):
    print(text, classify(text))
```

运行这一段无需数据库或模型接口。事件报告的输入和组件关系见 [系统设计](../docs/ARCHITECTURE.md)。
