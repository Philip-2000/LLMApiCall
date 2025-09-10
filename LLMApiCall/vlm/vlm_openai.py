import os
from openai import OpenAI

class VLMBases:
	def __init__(self, api_key_env_name, base_url, model):
		self.api_key = os.getenv(api_key_env_name)
		self.base_url = 'https://' + base_url
		self.model = model
		self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
	
	def api_call(self, user_prompt, system_prompt=None):
		response = self.client.chat.completions.create(
			model=self.model,
			messages=[
					{"role": "user", "content": user_prompt}
			] if system_prompt is None else [
				{"role": "system", "content": system_prompt}, 
				{"role": "user", "content": user_prompt}
			]
		)
		return response.choices[0].message.content.strip()
    
	def __call__(self, **kwargs):
		raise NotImplementedError("Subclasses should implement this method.")

class QwenVLMs(VLMBases):
    def __init__(self, model="qwen-vl-max-latest", url=""):
        super().__init__(api_key_env_name='QWEN_API_KEY',
                        base_url=url if len(url) else 'dashscope.aliyuncs.com/compatible-mode/v1',
                        model = model if len(model) else 'qwen-vl-max-latest')