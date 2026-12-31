import sys
import pprint
from loguru import logger
from pathlib import Path
from typing import Literal
import yaml
import os
from pydantic import BaseModel, Field
from const import LOG_PATH


# def _build_logger():
#     logger = logging.Logger("ForwardSoph")
#     thandler = TimedRotatingFileHandler(
#         filename=Path(LOG_PATH) / "soph.log", when="d", backupCount=10, encoding="utf-8"
#     )
#     formatter = logging.Formatter(
#         fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S",
#     )
#     thandler.setFormatter(formatter)
#     logger.addHandler(thandler)
#     logger.setLevel(cfg_obj.log_level)
def _build_logger():
    # 移除默认的 loguru handler, 通常是输出到 stderr
    logger.remove()
    # 添加新的 handler
    # filename 参数可以直接使用 Path 对象
    logger.add(
        Path(LOG_PATH) / "soph.log",
        rotation="1 day",  # 每天轮换, 相当于 when="d"
        retention="10 days",  # 保留 10 天的日志文件, 相当于 backupCount=10
        encoding="utf-8",
        level=cfg_obj.log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name} | {message}",
    )
    logger.add(sys.stdout, level=cfg_obj.log_level)


class SophteamConfig(BaseModel):
    """Sophteam 内部消息接口代理配置。

    2026-12 起，sophteam 拉新/活动额度只能在 sophteam 内部使用（不能和 sophnet API 共用）。
    开启后，代理会通过 sophteam 的内置消息接口驱动一个 agent 完成对话，消耗 sophteam 额度。
    """

    enabled: bool = False
    """是否启用 sophteam 模式（启用后 /v1/chat/completions 走 sophteam 内部接口）"""

    api_host: str = "https://sophteam.sophnet.com"
    """sophteam 站点地址"""

    token: str = ""
    """登录 sophteam.sophnet.com 后的 access token（localStorage key: sophteam.sophnet.session.v1 的 token 字段）"""

    refresh_token: str | None = None
    """可选：同一个 session 里的 refreshToken，用于 access token 过期后自动刷新"""

    server_id: str = "srv_sophteam"
    """工作区（server）id，个人空间为 srv_sophteam"""

    org_id: str = "srv_sophteam"
    """组织 id，用于创建 agent / 建立 DM 会话"""

    agent_id: str | None = None
    """可选：指定专门用于代理的 agent id；留空时自动查找（按 proxy_agent_name）或创建"""

    proxy_agent_name: str = "API Proxy"
    """自动查找/创建的代理专用 agent 名称"""

    auto_create_agent: bool = True
    """找不到专用 agent 时是否自动创建一个（需要 sophteam 账号有可用额度）"""

    request_timeout: float = 300
    """单次对话等待 agent 回复的最长时间（秒）"""

    models_cache_ttl: int = 300
    """模型列表缓存时间（秒）"""

    stream_chunk_size: int = 16
    """流式输出时每个 SSE chunk 的字符数（上游本身是一次性返回，这里用于模拟流式）"""

    stream_chunk_delay: float = 0.0
    """流式输出时每个 chunk 之间的间隔（秒）"""

    model_aliases: dict[str, str] = Field(default_factory=dict)
    """模型别名：请求中的 model -> sophteam 模型 id 或显示名"""

    default_model: str | None = None
    """可选：请求未传 model 时使用的 sophteam 模型（留空则用平台模型列表的第一个）"""


# 实际配置参数 todo pydantic
class Config(BaseModel):
    timeout: float = 10
    """
    连接 (connect) 超时 (秒)
    """

    api_host: str = "https://sophnet.com"
    """
    SophNet api host
    """

    proxy: str | None = None
    """
    转发请求代理
    """

    forward_chat_path: str = (
        "/api/open-apis/projects/Ar79PWUQUAhjJOja2orHs/chat/completions"
    )
    """
    转发目标的路径, 比如 openai `https://api.openai.com/v1/chat/completions` 则为 `/v1/chat/completions`
    """

    field_aliases: dict[str, str] = Field(default_factory=dict)
    """
    请求字段映射: 接收请求字段名->转发请求字段名

    Examples:
        - {"model": "model_id"}: 将请求接收到的字段 {"model": "xxx"} 转换为 {"model_id": "xxx"}, 然后向上游发送请求
    """

    api_keys: dict[str, str] = Field(default_factory=dict)
    """
    API 密钥映射: 接收请求 API KEY -> 转发请求 API KEY (上游 API KEY)
    """

    ip_whitelist: list[str] | None = None
    """
    接收请求 IP 白名单
    """

    ip_black_list: list[str] | None = None
    """
    接收请求 IP 黑名单

    Note:
        黑名单比白名单优先, 当 IP 同时处于黑名单和白名单, 禁止访问.
    """

    default_temperature: float = 0.6
    """
    LLM 请求默认温度
    """

    default_max_tokens: int = 10**8
    """
    LLM 默认最大 tokens 数
    """

    default_model: str = "DeepSeek-V3-Fast"
    """
    默认模型名称
    """

    connection_limit: int = 1000
    """
    HTTP 连接池连接数上限
    """

    connection_limit_per_host: int = 100
    """
    每个主机最大连接数限制
    """

    keepalive_timeout: int = 60
    """
    连接保持活跃时间 (秒)
    """

    models_cache_ttl: int = 300
    """
    缓存模型列表的时间 (秒)
    """

    force_close: bool = False
    """
    是否强制关闭连接, 当代理是轮询IP时, 启用以减少 429 too many requests 错误
    """

    workers: int | None = os.cpu_count()
    """
    新增: 工作进程数，默认为CPU核心数
    """

    log_level: Literal["INFO", "DEBUG", "WARNING", "ERROR"] = "INFO"
    """
    日志等级, 可选: "INFO", "DEBUG", "WARNING", "ERROR"
    """

    sophteam: SophteamConfig = Field(default_factory=SophteamConfig)
    """
    Sophteam 模式配置（默认关闭，保持原 sophnet 转发行为）
    """

    @property
    def validate_ip(self) -> bool:
        """
        是否使用 ip 过滤
        """
        return bool(self.ip_whitelist or self.ip_black_list)


def _redacted_config(cfg: Config) -> dict:
    """打印配置时隐藏 token / api key 等敏感值"""
    data = cfg.model_dump()
    st = data.get("sophteam") or {}
    for key in ("token", "refresh_token"):
        value = st.get(key)
        if value:
            st[key] = (value[:10] + "…") if len(value) > 10 else "***"
    if data.get("api_keys"):
        data["api_keys"] = {k: "***" for k in data["api_keys"]}
    return data


def _find_config_file() -> Path | None:
    """查找配置文件：SOPH_CONFIG 环境变量 > 当前目录 > 项目根目录 > src 目录"""
    env_path = os.environ.get("SOPH_CONFIG")
    candidates: list[Path] = [Path(env_path)] if env_path else []
    candidates += [
        Path("config.yml"),
        Path(__file__).resolve().parent.parent / "config.yml",
        Path(__file__).resolve().parent / "config.yml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


logger.info("Loading config...")
cfg_obj = Config()
_config_file = _find_config_file()
if _config_file is None:
    logger.warning("No config file, use default values.")
else:
    with open(_config_file, "r", encoding="utf-8") as f:
        cfg_obj = Config.model_validate(yaml.safe_load(f) or {}, strict=True)
        if cfg_obj.workers is None:
            cfg_obj.workers = os.cpu_count()
    logger.info(f"Loaded config from {_config_file}")
    # YAMLError and pydantic errors will panic
logger.info(f"Config loaded:\n{pprint.pformat(_redacted_config(cfg_obj))}")

_build_logger()
