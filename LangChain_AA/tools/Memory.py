from langchain_community.chat_models import ChatOllama
from langchain.schema import HumanMessage

# 1. 初始化 ChatOllama，指定本地模型名
llm = ChatOllama(
    model="qwen2.5",   # 或者 qwen2.5-coder
    temperature=0.1,   # 控制随机性
    base_url="http://192.168.10.128:11434"  # Ollama 默认监听端口
)

# 2. 发送请求
response = llm.invoke([
    HumanMessage(content="中国国庆节是哪一天")
])

print(response.content)
