import json
import time
from openai import OpenAI
import os
import base64
from rag_tool import kb_search
from prompt_modified import SYSTEM_SUM_PROMPT

temperature = 0

model = "phamhai/Llama-3.2-3B-Instruct-Frog"
openai_api_key = "hai"
openai_api_base = "http://localhost:8000/v1"

client_sum = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

# tools = None
extra_body={
    "temperature": temperature,
    "frequency_penalty": 0.5,
    "chat_template_kwargs": {"enable_thinking": False}
}

def get_reponse_from_sum(query, docs):
    messages = [
        {
            "role": "system",
            "content":  SYSTEM_SUM_PROMPT % docs
        }
    ]
    user_message= {
        "role": "user",
        "content": query,
    }
    messages.append(user_message)
    chat_completion = client_sum.chat.completions.create(messages=messages,
                                                    model=model,
                                                    extra_body=extra_body)
    model_output = chat_completion.choices[0].message.content
    return model_output
