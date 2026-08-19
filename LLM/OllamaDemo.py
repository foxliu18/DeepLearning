import ollama

def ask_ai(prompt, model='phi4:14b'):
    stream = ollama.chat(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        stream=True,  # 开启流式
    )

    for chunk in stream:
        # 获取增量内容并实时打印
        print(chunk['message']['content'], end='', flush=True)

ask_ai("用Python写一个快速排序算法")