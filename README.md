# XiaoHuChat

小狐 ChatBot 是一个基于 FastAPI 的本地聊天机器人服务，支持网页聊天、文件上传、QQ/NapCat 接入、代码执行、图片生成/识图和文件生成能力。

## 目录结构

```text
.
├── src/                 # Python 源码
├── web/                 # Web 页面
├── tests/               # 自动化测试
├── character.txt        # 角色配置
├── stem_docx_guidelines.md
├── requirements.txt     # Python 依赖
├── start.py             # 一键启动脚本
├── start.bat            # Windows 启动入口
├── open-monitor.bat     # 打开执行日志监控页
├── .env.example         # 配置模板
└── NapCat.Shell.Windows.OneKey.example.md
```

本地私有配置和运行数据默认放在项目内但不提交的 [XiaoHu_local_env/](XiaoHu_local_env/)：

```text
XiaoHu_local_env/
├── .env
├── NapCat.Shell.Windows.OneKey/
├── files/
├── images/
└── logs/
```

运行时生成的 `files/`、`images/`、`logs/`、`.env`、NapCat 本地运行态文件不会提交到仓库。

## 安装

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Windows PowerShell 可用：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 配置

编辑本地私有配置文件 `XiaoHu_local_env/.env`。Windows 下运行 [start.bat](start.bat) 时，如果该文件不存在，会自动从 [.env.example](.env.example) 复制一份；手动配置时也可以自己创建目录并复制模板：

```bash
mkdir -p XiaoHu_local_env
cp .env.example XiaoHu_local_env/.env
```

Windows PowerShell：

```powershell
New-Item -ItemType Directory -Force XiaoHu_local_env
copy .env.example XiaoHu_local_env\.env
```

至少配置：

```env
PROVIDER=openai
BASE_URL=https://api.example.com/v1
API_KEY=your_api_key_here
MODEL=your_model_here
```

`PROVIDER` 支持 `openai`、`anthropic`、`ollama`。使用 OpenAI 兼容接口时填写 `BASE_URL`、`API_KEY`、`MODEL`；使用 Ollama 时可把 `BASE_URL` 设为 `http://localhost:11434/v1`。

如果需要豆包图片生成或识图，再配置：

```env
ARK_API_KEY=your_ark_api_key_here
DOUBAO_IMAGE_MODEL=
DOUBAO_VISION_MODEL=
```

如果需要 QQ/NapCat 接入，再配置：

```env
NAPCAT_URL=http://localhost:3000
QQ_NUMBER=
MASTER_QQ=0
MASTER_NICK=
CQ_IMAGE_MODE=url
```

其他可选项包括网页跨域、公开访问地址、上传大小、图片/文件清理周期和沙箱 worker 参数，详见 [.env.example](.env.example)。

不要把 `.env`、`XiaoHu_local_env/` 或 NapCat 运行目录上传到公开仓库。

## 启动

Windows 下一键启动：

```bash
start.bat
```

[start.bat](start.bat) 会检查 Python、创建 `XiaoHu_local_env/.env`、安装依赖，然后调用 [start.py](start.py)。[start.py](start.py) 会启动 Web/API 服务，并在存在 NapCat 启动器时同时启动 NapCat。

仅启动 Web/API 服务：

```bash
python src/server.py
```

然后访问：

```text
http://localhost:8000
```

执行日志监控页：

```text
http://localhost:8000/exec-log/page
```

也可以在 Windows 下运行 [open-monitor.bat](open-monitor.bat) 直接打开监控页。

`start.py` 会按当前项目目录启动服务，因此项目文件夹改名后不需要修改路径。

## 接口概览

常用接口：

- `GET /`：网页聊天页面
- `GET /health`：健康检查
- `POST /session`：创建网页会话
- `POST /upload`：上传附件
- `POST /chat`：普通聊天
- `POST /chat/stream`：流式聊天
- `POST /reset`：重置会话
- `POST /qq/webhook`：NapCat/OneBot 回调
- `GET /monitor` 或 `GET /exec-log/page`：执行日志页面
- `GET /exec-log`、`GET /validation-log`、`GET /op-log`：日志接口
- `GET /images/stats`、`POST /images/cleanup`、`GET /files/stats`：运行文件统计和清理

## NapCat 说明

本仓库不建议提交完整 QQ/NapCat 运行时、`node_modules`、登录状态或生成文件。默认一键启动会从 `XiaoHu_local_env/NapCat.Shell.Windows.OneKey/NapCat.Shell/launcher.bat` 启动 NapCat；`loadNapCat.js` 是启动器按当前目录动态生成的文件，不应提交，避免写入本机绝对路径。

如果其他用户需要 QQ 接入，应自行安装并配置 NapCat，然后在 `XiaoHu_local_env/.env` 中填写本地服务地址。

## 发布前检查

上传 GitHub 前建议检查：

```bash
python -m compileall src start.py
pytest
```

并确认忽略规则生效：

```bash
git status --ignored --short
git check-ignore -v XiaoHu_local_env/.env XiaoHu_local_env/logs/xiaohu.log .claude/settings.local.json
```

再搜索是否残留敏感信息：

```text
API_KEY
token
secret
password
Authorization
Bearer
QQ_NUMBER
MASTER_QQ
E:/
C:/Users
```

公开部署前请先增加认证和访问控制；当前默认配置适合本机使用，不建议直接暴露到公网。
