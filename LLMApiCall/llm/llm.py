import os
from openai import OpenAI

class LLMBase:
	def __init__(self, api_key_env_name, base_url, model):
		self.api_key = os.getenv(api_key_env_name)
		self.base_url = 'https://' + base_url
		self.model = model
		self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

	
	def api_call(self, user_prompt, system_prompt=None, temperature=0.2, max_tokens=1024, stream=False):
		response = self.client.chat.completions.create(
			model=self.model,
			messages=[
				{"role": "user", "content": user_prompt}
			] if system_prompt is None else [
				{"role": "system", "content": system_prompt}, 
				{"role": "user", "content": user_prompt}
			],
			temperature=temperature,
			max_tokens=max_tokens,
			stream=stream
		)
		return response.choices[0].message.content.strip()

	def __call__(self, **kwargs):
		raise NotImplementedError("Subclasses should implement this method.")


	# def get_sentence_segments(self, frames, sentences):
	# 	description = ' '.join(sentences)
	# 	system_prompt = "请将下述视频描述分成若干段，每段用逗号分隔句子编号，输出格式为1;2,3;4,5;6  7,8,9（前面是分段，后面是整体描述）"
	# 	messages = [
	# 		{"role": "system", "content": system_prompt},
	# 		{"role": "user", "content": description}
	# 	]
	# 	response = client.chat.completions.create(
	# 		model=self.model,
	# 		messages=messages,
	# 		temperature=0.2,
	# 		max_tokens=1024,
	# 		stream=False
	# 	)
	# 	llm_output = response.choices[0].message.content.strip()
	# 	if ' ' in llm_output:
	# 		seg_part, _ = llm_output.split(None, 1)
	# 	else:
	# 		seg_part = llm_output
	# 	segments = [s for s in seg_part.split(';') if s.strip()]
	# 	n = len(frames)
	# 	m = len(segments)
	# 	seg_len = n // m if m > 0 else n
	# 	frame_segments = []
	# 	for i in range(m):
	# 		start = i * seg_len
	# 		end = (i+1) * seg_len if i < m-1 else n
	# 		frame_segments.append((start, end))
	# 	return frame_segments

class DeepSeekLLM(LLMBase):
	def __init__(self, model=""):
		super().__init__(api_key_env_name='DEEPSEEK_API_KEY',
						base_url='api.deepseek.com',
						model = model if len(model) else 'deepseek-chat')

class QwenLLM(LLMBase):
	def __init__(self, model="", url=""):
		super().__init__(api_key_env_name='QWEN_API_KEY',
						base_url=url if len(url) else 'dashscope.aliyuncs.com/compatible-mode/v1',
						model = model if len(model) else 'qwen-vl-max')

class ChatLLM(LLMBase):
	def __init__(self, model="", url=""):
		super().__init__(api_key_env_name='OPENAI_API_KEY',
						base_url=url if len(url) else 'api.openai.com/v1',
						model = model if len(model) else 'gpt-4-vision-preview')

class DoubaoLLM(LLMBase):
	def __init__(self, model="", url=""):
		raise NotImplementedError("Doubao LLM is not implemented yet.")
		super().__init__(api_key_env_name='DOUBAO_API_KEY',
						base_url=url if len(url) else 'api.douban.com/v1',
						model = model if len(model) else 'doubango-1.0')

class DummyLLM(LLMBase):
	def get_sentence_segments(self, frames, sentences):
		n = len(frames)
		m = len(sentences)
		seg_len = n // m
		segments = []
		for i in range(m):
			start = i * seg_len
			end = (i+1) * seg_len if i < m-1 else n
			segments.append((start, end))
		return segments
