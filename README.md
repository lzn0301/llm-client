# llm-client

面向多项目复用的轻量化 Python LLM 公共客户端库，基于官方 `google-genai` 与 `httpx` 构建，聚焦 **集中统一密钥管理**、**免费/付费分层路由**、**稳定性防卡死** 与 **跨厂商自动兜底**。

## 核心特性

- **本机全局密钥统一管理**：自动从 `~/.config/llm-client/.env`（Windows 为 `C:\Users\<用户名>\.config\llm-client\.env`）加载共享 API Key，外层业务项目无需在每个 `.env` 中重复复制密钥；同时严格保留「显式参数 > 进程/项目 `.env` > 全局 `.env`」的覆盖优先级，兼容 GitHub Actions / Docker 云端部署。
- **免费池 / 付费池分层路由 (`LLM_ROUTING_MODE`)**：支持 `free_first`（免费 Key 优先，限流/配额耗尽自动切付费 Key）、`paid_first`（付费 Key 优先，免费池备援）、`free_only`、`paid_only` 四种模式，可按项目单独配置。
- **占位符密钥过滤**：自动识别并忽略 `.env` 模板中遗留的 `your-openai-api-key`、`xxxxx`、`<API_KEY>` 等占位符，避免无效兜底请求。
- **逻辑档位路由与动态注册表**：通过 `lite` / `flash` / `pro` / `image` 等档位解耦具体模型名（`flash` 默认优先 `gemini-4-hydrogen`，`image` 默认优先 `gemini-nano-banana-3`）；支持本地 `model_registry.json` 与远端 `LLM_REGISTRY_URL` 热更新。
- **Nano Banana 3 进阶图像能力**：基于 `google-genai>=3.8.0` Interactions API（`v1beta`）原生支持透明底 RGBA PNG（`background="transparent"`）、单图多图层拆解（`decompose_layers`）、分层可编辑 SVG（`generate_svg_layers` / `task="svg_layering"`）与 2K/4K/8K 原生高清放大（`upscale_image` / `task="upscale"`）。
- **强制单次请求超时与自动重试**：为每次 Gemini 调用显式注入超时控制，遇到 `503`、`429`、`500`、超时、`Server disconnected` 或 `404` 自动降级切换模型与密钥层级；在 `free_first` 模式下识别免费池 `limit: 0` 零配额报错并秒切付费池。
- **跨厂商无缝兜底**：当 Gemini 所有候选模型与密钥层级均不可用且配置了 `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY` 时，纯文本/JSON 请求自动切换至 DeepSeek / OpenAI 兼容接口继续完成任务。

## 安装

本地开发可编辑安装：

```bash
pip install -e ../llm-client
```

或从 GitHub 安装：

```bash
pip install git+https://github.com/lzn0301/llm-client.git@main
```

## 环境变量配置

推荐在 `~/.config/llm-client/.env` 中集中存放密钥（切勿提交至任何 Git 仓库）：

```env
GEMINI_FREE_API_KEYS=你的免费GeminiKey1,可选免费Key2
GEMINI_PAID_API_KEY=你的付费GeminiKey
DEEPSEEK_API_KEY=你的DeepSeekKey
LLM_ROUTING_MODE=free_first
```

外层项目自身 `.env` 中只需按业务需要配置路由策略（无需再写 Key）：

```env
LLM_ROUTING_MODE=paid_first
```

支持的变量说明：
- `GEMINI_FREE_API_KEYS`：免费 Gemini API Key 列表（英文逗号分隔）
- `GEMINI_PAID_API_KEY` / `GEMINI_PAID_API_KEYS`：付费 Gemini API Key
- `GEMINI_API_KEY` / `GOOGLE_API_KEY`：单 Key 模式（如 GitHub Actions CI 或单项目覆盖）
- `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`：跨厂商兜底密钥
- `LLM_ROUTING_MODE`：可选 `free_first`（默认）、`paid_first`、`free_only`、`paid_only`
- `LLM_FALLBACK_BASE_URL` / `OPENAI_BASE_URL`：可选，兼容接口基础地址（使用 DeepSeek 时默认 `https://api.deepseek.com/v1`）
- `LLM_CLIENT_ENV_FILE`：可选，指定全局配置文件路径（设为 `""` 可禁用读取全局文件）
- `LLM_REGISTRY_URL`：可选，远端 `model_registry.json` 拉取地址

## 使用示例

```python
from llm_client import LLMClient

client = LLMClient()

# 1. 按逻辑档位调用文本生成（自动读取全局 ~/.config/llm-client/.env 并按路由策略执行降级）
text = client.generate("用一句话总结今天的重点", tier="flash")

# 2. 显式指定项目路由策略
paid_client = LLMClient(routing_mode="paid_first")
data = paid_client.generate_json("返回包含 title 和 tags 的 JSON 对象", tier="flash")

# 3. 原生图片生成（若免费 Key 不支持或限流，在 free_first 下也会自动切到付费 Key）
image_bytes = client.generate_image("A serene emerald pendant on white linen", tier="image")

# 4. 多图参考修图 + 严格锁定模型（禁止静默降级）+ 获取命中元信息
result = client.generate_images_with_meta(
    "保留主体首饰结构，替换为柔和清晨窗光亚麻桌面",
    reference_images=["ref_product.jpg", "ref_lighting.png"],
    model="image_pro",
    strict_model=True,
    aspect_ratio="4:5",
    image_size="2K",
)
print(result.model, result.key_tier, result.fallback_used)

# 5. Nano Banana 3 进阶能力：透明底 RGBA PNG / 原生高清放大 / 分层可编辑 SVG / 多图层拆解
png_rgba = client.generate_image(
    "A minimalist champagne gold lotus pendant, isolated centered object",
    background="transparent",
    image_size="1K",
)

upscaled = client.upscale_image("low_res_product.png", image_size="2K")  # 支持 2K / 4K / 8K，自动保留透明通道

svg_res = client.generate_svg_layers("Luxury jewelry promo badge with editable text 'ZENIORA'")
Path("badge.svg").write_text(svg_res.svg_text, encoding="utf-8")

layers_res = client.decompose_layers("product_scene.jpg")  # 返回背景层 + 多个透明前景 RGBA 图层
```

## 命令行生图 / 修图工具 (`llm-image`)

安装后可直接使用内置零依赖 CLI（或 `python -m llm_client.cli`）进行单张/多参考图修图、批量抽卡、透明底抠图、分层 SVG 与 2K/4K/8K 高清放大：

```bash
# 锁定 image_pro 结合多张参考图并发抽 4 张，并保存每张图的模型/耗时元信息
llm-image "将两张参考图融合为高级珠宝静物大片" \
  --refs a.jpg b.jpg \
  --model image_pro --strict \
  --aspect 4:5 --size 2K \
  --n 4 --out ./outputs --save-meta

# Nano Banana 3 原生透明底 RGBA PNG
llm-image "Minimalist champagne gold lotus pendant, isolated object" \
  --background transparent --size 1K --out pendant.png

# Nano Banana 3 原生高清放大（自动保留原图比例与透明通道，可省略 prompt）
llm-image --refs input.png --task upscale --size 4K --out upscaled_4k.png

# Nano Banana 3 分层可编辑 SVG（同时保存 .svg 与预览 .png）
llm-image "Minimalist promo badge with editable text 'ZENIORA'" \
  --task svg_layering --out ./svg_out --prefix badge
```

## 全局工具安装与一键同步下游项目 (`llm-sync-all`)

通过 `uv tool` 全局安装可编辑版本后，在任意目录都可直接调用最新版 `llm-image` 与 `llm-sync-all`：

```bash
# 全局安装（绑定当前仓库源码，后续改代码自动生效）
uv tool install --editable .

# 当上游 google-genai 等 SDK 有大版本更新时，一键同步同级所有引用 llm-client 的 uv 项目
llm-sync-all --dry-run
llm-sync-all
```
