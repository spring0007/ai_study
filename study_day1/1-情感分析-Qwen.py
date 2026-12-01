#!/usr/bin/env python
# coding: utf-8

# In[1]:


import json
import os
import dashscope
from dotenv import load_dotenv

# 加载项目根目录的 .env 文件到环境变量
load_dotenv()

# 从环境变量中，获取 DASHSCOPE_API_KEY
api_key = os.environ.get('DASHSCOPE_API_KEY')
if not api_key:
    raise ValueError('未找到 DASHSCOPE_API_KEY，请在项目根目录的 .env 文件中配置')
dashscope.api_key = api_key

# 封装模型响应函数
def get_response(messages):
    response = dashscope.Generation.call(
        model='deepseek-v4-pro',
        messages=messages,
        result_format='message'  # 将输出设置为message形式
    )
    return response
    
review = '这款音效特别好 给你意想不到的音质。'
messages=[
    {"role": "system", "content": "你是一名舆情分析师，帮我判断产品口碑的正负向，回复请用一个词语：正向 或者 负向"},
    {"role": "user", "content": review}
  ]

response = get_response(messages)
if response.status_code != 200:
    print(f"调用失败: status_code={response.status_code}, code={response.code}, message={response.message}")
else:
    print(response.output.choices[0].message.content)

