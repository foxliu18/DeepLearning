import gradio as gr
import ollama


# 1. 获取本地已安装的模型列表，用于下拉框选择
def get_local_models():
    models_info = ollama.list()
    return [m['model'] for m in models_info['models']]


# 2. 核心预测函数
def predict(message, history, model_name, system_prompt, temperature, num_ctx):
    """
    message: 当前用户的输入
    history: 自动维护的对话历史 (Gradio 提供的格式)
    """
    # 将 Gradio 的 history 转换为 Ollama 的 messages 格式
    formatted_messages = [{"role": "system", "content": system_prompt}]
    for user_msg, ai_msg in history:
        formatted_messages.append({"role": "user", "content": user_msg})
        formatted_messages.append({"role": "assistant", "content": ai_msg})

    formatted_messages.append({"role": "user", "content": message})

    # 调用 Ollama 流式输出
    try:
        stream = ollama.chat(
            model=model_name,
            messages=formatted_messages,
            stream=True,
            options={
                "temperature": temperature,
                "num_ctx": num_ctx,  # 动态设置上下文长度
            }
        )

        response_content = ""
        for chunk in stream:
            token = chunk['message']['content']
            response_content += token
            yield response_content  # 实时返回给前端

    except Exception as e:
        yield f"发生错误: {str(e)}"


# 3. 构建 Gradio 界面
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 4070 Ti 本地大模型工作台 (Ollama + Gradio)")

    with gr.Row():
        # 左侧配置栏
        with gr.Column(scale=1):
            model_dropdown = gr.Dropdown(
                choices=get_local_models(),
                value="phi4:14b",
                label="选择模型"
            )
            system_input = gr.Textbox(
                value="你是一个专业的AI助手。",
                label="系统提示词 (System Prompt)",
                lines=3
            )
            temp_slider = gr.Slider(
                minimum=0, maximum=1.5, value=0.7, step=0.1,
                label="温度 (Temperature)"
            )
            ctx_slider = gr.Slider(
                minimum=2048, maximum=16384, value=8192, step=1024,
                label="上下文长度 (num_ctx)"
            )
            clear_btn = gr.Button("清除对话历史")

        # 右侧聊天框
        with gr.Column(scale=4):
            chat_gui = gr.ChatInterface(
                fn=predict,
                additional_inputs=[model_dropdown, system_input, temp_slider, ctx_slider],
                fill_height=True
            )

# 4. 启动应用
if __name__ == "__main__":
    # share=True 可以生成一个临时的公网访问链接
    demo.launch(server_name="127.0.0.1", server_port=7860)