#!/usr/bin/env python
# coding: utf-8

# In[1]:

import dashscope
import os
from dotenv import load_dotenv

# 加载项目根目录的 .env 文件到环境变量
load_dotenv()

# 从环境变量中，获取 DASHSCOPE_API_KEY
api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.api_key = api_key

# 封装模型响应函数
def get_response(messages):
    response = dashscope.Generation.call(
        model='deepseek-v4-pro',  # 百炼当前支持的 DeepSeek 模型
        messages=messages,
        result_format='message'  # 将输出设置为message形式
    )
    return response

# 测试对话
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "你好，你是什么大模型？"}
]

if  __name__ == '__main__':
    response = get_response(messages)
    if response is not None and  response.output is not None:
        print(response.output.choices[0].message.content)

