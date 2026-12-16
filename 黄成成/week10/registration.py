from tavily import TavilyClient

client = TavilyClient("tvly-4V7eLU-9vZRMxwLRQpfZXLOA2P6vBkqcpMkF8FAzbmW3LFj7a")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "使用 Tavily 搜索引擎进行高级网络搜索，返回指定查询的结果，包含网站 favicon 与用量统计。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要执行的网络搜索查询内容。"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch",
            "description": "从给定的 URL 提取网页正文内容，返回提取结果，包含 favicon 与用量统计。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要提取内容的网页 URL。"
                    }
                },
                "required": ["url"]
            }
        }
    }
]

def dispatch(function_name, *args, **kwargs):
    if function_name == "search":
        return search(*args, **kwargs)
    elif function_name == "fetch":
        return fetch(*args, **kwargs)
    else:
        raise ValueError(f"Unknown function: {function_name}")

def search(query):
    # Implement the search logic here
    response = client.search(
                query=query,
                search_depth="advanced",
                include_favicon=True,
                include_usage=True
            )
    return response

def fetch(url): 
    # Implement the fetch logic here
    response = client.extract(
                    urls=[url],
                    extract_depth="advanced",
                    include_favicon=True,
                    include_usage=True
                )
    return response