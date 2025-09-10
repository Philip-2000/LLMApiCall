
# ================= VLM相关实现 =====================
import os

class VLMBase:
    def __init__(self, api_key_env_name, base_url, model):
        self.api_key = os.getenv(api_key_env_name)
        self.base_url = 'https://' + base_url
        self.model = model

    def __call__(self, **kwargs):
        raise NotImplementedError("Subclasses should implement this method.")



class QwenVLM(VLMBase):
    def __init__(self, model="", api_key_env=""):
        super().__init__(api_key_env_name=api_key_env if len(api_key_env) else 'QWEN_API_KEY',
                         base_url='',
                         model=model if len(model) else 'qwen-vl-max-latest')
        #https://help.aliyun.com/zh/model-studio/vision/?spm=a2c4g.11186623.0.i5#356cfd6a142g3

    def api_call(self, user_prompt, system_prompt=None):
        from dashscope import MultiModalConversation
        messages = [
            {'role':'user', 'content': user_prompt}
        ] if system_prompt is None else [
            {"role": "system", "content": system_prompt},
            {'role':'user', 'content': user_prompt}
        ]
        response = MultiModalConversation.call(
            api_key=self.api_key,
            model=self.model,
            messages=messages) #print(response)
        return response["output"]["choices"][0]["message"].content[0]["text"]

    @staticmethod
    def video_img_seq(img_seq, fps=2):
        return {'video': ["file://"+i for i in img_seq], "fps": fps}

    @staticmethod
    def video_img_folder(folder, fps=2, original_fps=4, ext=".jpg"):
        assert original_fps % fps == 0, "original_fps should be multiple of fps"
        step = original_fps // fps
        img_seq = [os.path.join(folder, f) for i, f in enumerate(sorted(os.listdir(folder))) if i % step == 0 and f.endswith(ext)]
        return {'video': ["file://"+i for i in img_seq], "fps": fps}

    @staticmethod
    def video_file(video_path, fps=2):
        return {"video": "file://"+video_path, "fps": fps}

    @staticmethod
    def img(img_path):
        return {"image": "file://"+img_path}

    @staticmethod
    def text(text):
        return {"text": text}


    # def get_sentence_segments(self, frames, sentences):
    #     # 这里只做单帧示例，实际可批量处理
    #     # 假设每个句子都要和所有帧做匹配，实际可按需优化
    #     # 这里只返回均匀分段，实际应调用API
    #     import tempfile
    #     import os
    #     temp_dir = tempfile.mkdtemp(prefix="vlm_frames_")
    #     image_paths = []
    #     for idx, img in enumerate(frames):
    #         img_path = os.path.join(temp_dir, f"{idx:04d}.jpg")
    #         img.save(img_path)
    #         image_paths.append(f"file://{img_path}")

    #     # 下面是伪代码，实际API调用需根据VLM支持的多图输入格式调整
    #     n = len(image_paths)
    #     m = len(sentences)
    #     seg_len = n // m if m > 0 else n
    #     segments = []
    #     for i in range(m):
    #         start = i * seg_len
    #         end = (i+1) * seg_len if i < m-1 else n
    #         segments.append((start, end))

    #     # # 真实API调用示例（单帧）：
    #     messages = [{"role": "system", "content": [{"text": "You are a helpful assistant."}]},
    #                 {'role':'user', 'content': [{'image': image_path} for image_path in image_paths]
    #                 + [{'text': '图中描绘的是什么景象?'}]}]
    #     response = MultiModalConversation.call(
    #         api_key=self.api_key,
    #         model=self.model,
    #         messages=messages)
    #     print(response["output"]["choices"][0]["message"].content[0]["text"])

    #     return segments

class DeepSeekVLM(VLMBase):
    def __init__(self, model=""):
        super().__init__(api_key_env_name='DEEPSEEK_API_KEY',
                         base_url='',
                         model=model if len(model) else 'deepseek-v1')

    def api_call(self, user_prompt, system_prompt=None):
        raise NotImplementedError("DeepSeekVLM api_call not implemented yet.")

"""
local_path1 = "football1.jpg"
local_path2 = "football2.jpg"
local_path3 = "football3.jpg"
local_path4 = "football4.jpg"

image_path1 = f"file://{local_path1}"
image_path2 = f"file://{local_path2}"
image_path3 = f"file://{local_path3}"
image_path4 = f"file://{local_path4}"

messages = [{"role": "system",
                "content": [{"text": "You are a helpful assistant."}]},
                {'role':'user',
                # 若模型属于Qwen2.5-VL系列且传入图像列表时，可设置fps参数，表示图像列表是由原视频每隔 1/fps 秒抽取的，其他模型设置则不生效
                'content': [{'video': [image_path1,image_path2,image_path3,image_path4],"fps":2},
                            {'text': '这段视频描绘的是什么景象?'}]}]
response = MultiModalConversation.call(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    model='qwen-vl-max-latest',  # 此处以qwen-vl-max-latest为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/models
    messages=messages)

print(response["output"]["choices"][0]["message"].content[0]["text"])

"""