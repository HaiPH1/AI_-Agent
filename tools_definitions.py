import json
import time
from openai import OpenAI
import os
import re
import base64
from rag_tool import kb_search
from sum_tools import get_reponse_from_sum
import pandas as pd
from tqdm import tqdm
import string
#from unidecode import unidecode
from eval_gemini import evaluate_response

from prompt_modified import SYSTEM_PROMPT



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
        "name": "knowledge_base_search",
        "description": "Sử dụng công cụ này để tìm kiếm các kiến thức, định nghĩa, khái niệm chuyên sâu liên quan đến các môn học, lĩnh vực chuyên ngành cụ thể từ một kho kiến thức cho trước.",
        "parameters": {
            "properties": {
                "query": {
                    "description": "Câu hỏi, yêu cầu hoặc lệnh của người dùng. Hãy mô tả càng cụ thể càng tốt để có được kết quả chính xác nhất.",
                    "type": "string",
                },
            },
        'type': 'object'
        }
    },
    {
        "name": "general_web_search",
        "description": "Sử dụng công cụ này để tìm kiếm các thông tin chung, tin tức, sự kiện hoặc bất kỳ chủ đề nào không thuộc kiến thức chuyên ngành. Công cụ này sẽ tìm kiếm trên toàn bộ internet.",
        "parameters": {
            "properties": {
                "query": {
                    "description": "Câu hỏi, yêu cầu hoặc lệnh của người dùng. Hãy mô tả càng cụ thể càng tốt để có được kết quả tốt nhất.",
                    "type": "string",
                },
            },
        'type': 'object'
        }
    },
    
]


for i in range(len(tools)):
    tools[i] = {
        "type": "function",
        "function": tools[i],
    }


sys_turn = {
        "role": "system",
        "content": SYSTEM_PROMPT
    }


extra_body={
    "temperature": temperature,
    "max_tokens": 16000,
    "chat_template_kwargs": {"enable_thinking": False}
}

def test_convs(convs, chat_history=[("", "")]):
    messages = [sys_turn]
    output_responses = []
    i = 0
    if type(convs) is str:
        convs = [convs]
    for user_input in convs:
        i += 1
        # print(i, len(convs))
        print("User input:", user_input)
        user_message= {
            "role": "user",
            "content": user_input,
        }
        messages.append(user_message)
        
        chat_completion = client.chat.completions.create(messages=messages,
                                                    model=model,
                                                    tools=tools,
                                                    tool_choice="auto",
                                                    extra_body=extra_body)
        # print("Assistant: ", chat_completion)
        if chat_completion.choices[0].message.tool_calls:
            tool_calls = chat_completion.choices[0].message.tool_calls
            # print("Assistant (Tool Call): ", tool_calls)
            assistant_message = {
                "role": "assistant",
                "tool_calls": tool_calls,
            }
            query = json.loads(tool_calls[0].function.arguments)['query']
            # print("Query:", query)
            tool_response = kb_search(query, tool_calls[0].function.name, topk=3)
            # print(get_reponse_from_sum(user_input, tool_response))
            # print("*****#######")
            response_message = {
                'role': 'assistant',
                'content': get_reponse_from_sum(user_input, tool_response)
            }
            tool_response = {
                'role': 'tool',
                'name': tool_calls[0].function.name,
                'content': response_message['content']
            }
            messages.extend([assistant_message, tool_response, response_message])
            # print("Tool response: ", response_message)
            time.sleep(1)
        else:
            model_output = chat_completion.choices[0].message.content
            response_message = {
                "role": "assistant",
                "content": model_output,
            }
            messages.extend([response_message])
        output_responses.append(response_message['content'])
       
        # print(response_message['content'])
        # print(len(messages))
        # print('*****')
    print("Bot response:", output_responses[0])
    return output_responses[0] if len(output_responses) == 1 else output_responses
if __name__ == "__main__":
    test_convs(["thời tiết hôm nay thế nào?"])
    # with open("question.txt", "r", encoding="utf-8") as f:
    #     questions = [line.strip() for line in f if line.strip()][:2]
    
    
    # answers = [test_convs([question]) for question in tqdm(questions, desc="Đang xử lý câu hỏi")]
    
    
    # df = pd.DataFrame({
    #     "question": questions,
    #     "model_answer": answers
    # })
    
    
    # df.to_csv("model_outputs.csv", index=False, encoding="utf-8-sig")
    # print("Đã lưu kết quả vào model_outputs.csv")