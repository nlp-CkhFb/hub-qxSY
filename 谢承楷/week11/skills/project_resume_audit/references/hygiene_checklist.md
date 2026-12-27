# 开源合规体检细则（按需加载参考）

## 1. 风险分级标准

### 高风险（发布 GitHub 前必须修复）
1. **疑似真实凭证/密钥**：代码中出现形如 `sk-`、`AIza`、`ghp_`、`xoxb-`、或直接赋值的非占位 `API_KEY` / `SECRET` / `TOKEN`。
2. **个人隐私或不可移植的绝对路径**：源码（`.py` / `.ts` / `.js` / `.ps1` / `.sh`）中写死个人盘符或用户目录，如 `C:\Users\<name>\`、`F:\...`、`/Users/<name>/`，且没有提供环境变量覆盖或 `.env` 读取机制。
3. **误入库的大体积模型或构建产物**：`.gguf`、`.safetensors`、`.pt`、`.pth`、`.onnx`、`node_modules/`、本地缓存数据库等，若未被 `.gitignore` 忽略会导致仓库膨胀或上传失败。

### 中风险（强烈建议补齐）
1. **缺少 `.gitignore` 或忽略规则不全**：未忽略 `__pycache__/`、`.env`、`*.pyc`、`.DS_Store`、临时输出目录。
2. **缺少 `.env.example`**：项目使用了环境变量但没有给出配置模板，他人克隆后无法运行。
3. **缺少可复现入口或基础测试**：无 `requirements.txt` / `pyproject.toml` / `package.json`，或没有最小自测用例与运行命令示例。

### 低风险（完善开源友好度）
1. **缺少 `LICENSE`**：未声明 MIT / Apache-2.0 等开源协议，他人默认无权使用或二次开发。
2. **文档缺少截图或架构说明**：`README.md` 只有标题，缺少目录结构与参数说明。

## 2. 误报排查原则
- **`.env.example` / `README.md` 中的占位符**：例如 `DEEPSEEK_API_KEY=your_key_here`、`LLM_LOCAL_GGUF=/path/to/model.gguf` 属于正确示范，不要误判为泄露。
- **文档中的复现记录**：在教学记录或个人操作日志里记录本地调试命令属正常说明，但应提示核心 `.py` 源码不得写死机器专属路径。
