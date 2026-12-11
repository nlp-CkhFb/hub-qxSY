import openai

MODEL = "Qwen/Qwen3-1.7B"

class FileOriginationModel:
    def __init__(self, api_key: str, base_url: str, model_name: str = MODEL):
        self.model_name = model_name
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, messages: list[dict], tools: list[dict]):
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = self.client.chat.completions.create(**kwargs)
        print(f"[DEBUG] 模型调用完成，返回： {response.choices[0].message}， 耗时 {response.usage.total_tokens} token")
        return response.choices[0].message, response.usage