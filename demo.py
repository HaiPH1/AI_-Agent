import json
import time
from openai import OpenAI
import os
import pandas as pd
from tqdm import tqdm
import gradio as gr


def kb_search(query, tool_name, topk=3):
    print(f"--- [SINGLE TURN] Đang thực hiện giả lập Tool Call: {tool_name} ---")
    print(f"--- Query: {query} ---")
    return json.dumps([
        {"title": "Thông tin về " + query, "content": f"Đây là nội dung chi tiết được tìm thấy trong cơ sở tri thức về '{query}'. Phương pháp Top-down rất hiệu quả cho nhà cao tầng."},
        {"title": "Nguồn tham khảo khác", "content": "Tiêu chuẩn TCVN liên quan đến thiết kế cũng đề cập tới các vấn đề cần lưu ý."}
    ], ensure_ascii=False)


SYSTEM_PROMPT = "Bạn là một trợ lý AI hữu ích, chuyên gia trong lĩnh vực xây dựng. Hãy trả lời câu hỏi của người dùng một cách ngắn gọn, chính xác và chỉ dựa vào thông tin được cung cấp nếu có."

temperature = 0
model = "phamhai/Llama-3.2-3B-Instruct-Frog" 
openai_api_key = "hai"
openai_api_base = "http://localhost:8000/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "knowledge_base_search",
            "description": "Sử dụng công cụ này để tìm kiếm các kiến thức, định nghĩa, khái niệm chuyên sâu liên quan đến các môn học, lĩnh vực chuyên ngành cụ thể từ một kho kiến thức cho trước.",
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string", "description": "Câu hỏi, yêu cầu hoặc lệnh của người dùng." } },
                "required": ["query"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "general_web_search",
            "description": "Sử dụng công cụ này để tìm kiếm các thông tin chung, tin tức, sự kiện hoặc bất kỳ chủ đề nào không thuộc kiến thức chuyên ngành.",
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string", "description": "Câu hỏi, yêu cầu hoặc lệnh của người dùng." } },
                "required": ["query"],
            }
        }
    },
]

sys_turn = {"role": "system", "content": SYSTEM_PROMPT}
extra_body = {"temperature": temperature, "max_tokens": 16000}


def get_single_turn_response(user_message):
    """
    Xử lý một câu hỏi duy nhất mà không cần biết đến lịch sử hội thoại.
    """
    
    messages = [
        sys_turn,
        {"role": "user", "content": user_message}
    ]
    
    
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model,
        tools=tools,
        tool_choice="auto",
        extra_body=extra_body
    )
    response_message = chat_completion.choices[0].message

    
    if response_message.tool_calls:
        tool_calls = response_message.tool_calls
        messages.append(response_message)
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            query = json.loads(tool_call.function.arguments)['query']
            
            
            tool_response_content = kb_search(query, function_name)
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": tool_response_content,
            })
        
        
        final_completion = client.chat.completions.create(
            messages=messages,
            model=model,
            extra_body=extra_body
        )
        final_response = final_completion.choices[0].message.content
    else:
        
        final_response = response_message.content
        
    return final_response


def respond_for_ui(user_message, chat_history):
    """
    Hàm này kết nối logic single-turn với giao diện người dùng.
    Nó KHÔNG sử dụng `chat_history` để suy luận, chỉ để hiển thị.
    """
    if not user_message.strip():
        return "", chat_history

    
    bot_message = get_single_turn_response(user_message)
    
    
    chat_history.append([user_message, bot_message])
    
    return "", chat_history



custom_css = """
/* --- CSS giữ nguyên như file trước --- */
:root { --color-background: #0B0F19; --color-container-bg: #1F2937; --color-input-bg: #374151; --color-text-primary: #E2E8F0; --color-text-secondary: #94A3B8; --color-accent: #4F46E5; --color-accent-hover: #6366F1; --color-border: #4B5563; }
.gradio-container { background: var(--color-background); font-family: 'Inter', sans-serif; }
#header { text-align: center; padding: 2rem 1rem; border-bottom: 1px solid var(--color-border); }
#header h1 { color: var(--color-text-primary); font-size: 2.5rem; font-weight: 700; }
#header p { color: var(--color-text-secondary); font-size: 1.1rem; }
#chatbot { background: var(--color-container-bg); border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); border: none; min-height: 60vh; }
#chatbot .message-bubble { background-color: var(--color-input-bg) !important; color: var(--color-text-primary) !important; border-radius: 8px !important; }
#chatbot .message-bubble.user { background-color: var(--color-accent) !important; color: white !important; }
#input-group { background-color: var(--color-container-bg); border-radius: 12px; padding: 0.5rem; box-shadow: 0 -4px 12px rgba(0,0,0,0.1); }
#msg-textbox textarea { background-color: var(--color-input-bg); color: var(--color-text-primary); border: 1px solid var(--color-border); border-radius: 8px; transition: all 0.2s ease; }
#msg-textbox textarea:focus { border-color: var(--color-accent); box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.4); }
#submit-btn { background-color: var(--color-accent); color: white; border: none; border-radius: 8px; font-weight: 600; transition: background-color 0.2s ease, transform 0.1s ease; }
#submit-btn:hover { background-color: var(--color-accent-hover); transform: scale(1.03); }
#examples { padding: 1rem; }
#examples .example-button { background-color: var(--color-input-bg); color: var(--color-text-secondary); border: 1px solid var(--color-border); transition: all 0.2s ease; }
#examples .example-button:hover { background-color: var(--color-border); color: var(--color-text-primary); }
#footer { text-align: center; color: var(--color-text-secondary); padding: 2rem 1rem; font-size: 0.9rem; }
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Base()) as demo:
    with gr.Row():
        gr.HTML("""
            <div id="header">
                <h1>🤖 Trợ lý ảo AI - Đồ án Tốt nghiệp (Single-Turn)</h1>
                <p>Trợ lý ảo hỗ trợ sinh viên ĐHXD (Mỗi câu hỏi là độc lập, không có trí nhớ)</p>
            </div>
        """)
    
    chatbot = gr.Chatbot(
        elem_id="chatbot",
        label="Trợ lý ảo học tập",
        avatar_images=("user_avatar.png", "bot_avatar.png"),
        bubble_full_width=False,
        height=600
    )
    
    with gr.Row():
        with gr.Group(elem_id="input-group"):
            with gr.Row():
                msg_textbox = gr.Textbox(
                    elem_id="msg-textbox",
                    placeholder="Nhập câu hỏi của bạn...",
                    show_label=False, container=False, scale=7,
                )
                submit_btn = gr.Button("Gửi", variant="primary", elem_id="submit-btn", scale=1)
    with gr.Row():
        gr.Examples(
            elem_id="examples",
            examples=[
                "Tin tức mới nhất về việc ứng dụng AI trong ngành xây dựng là gì?",
                "Giá vàng hôm nay bao nhiêu?",
                "Trình bày các tiêu chuẩn cần lưu ý khi thiết kế móng cọc cho nhà cao tầng?",
                "Hãy giải thích về phương pháp thi công Top-down trong xây dựng tầng hầm.",
            ],
            inputs=msg_textbox, label="Hoặc thử một trong các câu hỏi sau:"
        )
    gr.Markdown("*Demo được phát triển bởi Phạm Hữu Hải*", elem_id="footer")

    
    msg_textbox.submit(
        fn=respond_for_ui, 
        inputs=[msg_textbox, chatbot], 
        outputs=[msg_textbox, chatbot]
    )
    submit_btn.click(
        fn=respond_for_ui, 
        inputs=[msg_textbox, chatbot], 
        outputs=[msg_textbox, chatbot]
    )


if __name__ == "__main__":
    
    print("--- Khởi chạy giao diện Web Gradio ở chế độ Single-Turn ---")
    demo.launch(share=True, debug=True)