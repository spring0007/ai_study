# -*- coding: utf-8 -*-
"""
和风天气 + 通义千问 Function Call 示例

流程：
1. 用户在网页顶部输入城市（默认北京），或通过命令行参数指定
2. 通义千问通过 function call 决定调用 get_current_weather
3. get_current_weather 调用和风天气 API：
   GeoAPI 城市搜索 -> 实时天气 + 7 天预报 + 空气质量
4. 页面同时展示大模型返回的天气回答和天气卡片（和风天气数据），
   静态模式会把页面写入本地 HTML 并自动用浏览器打开

运行前在项目根目录 .env 中配置：

    # 和风天气控制台 -> 设置 -> API Host，复制形如 https://xxxxxx.re.qweatherapi.com 的地址
    QWEATHER_API_HOST=https://xxxxxx.re.qweatherapi.com

    # 和风天气控制台 -> 项目管理 -> 创建项目后生成的 API Key
    QWEATHER_API_KEY=你的和风天气 API Key

    # 可选：用 JWT 代替 API Key
    # QWEATHER_JWT=你的 JWT Token

    # 通义千问（DashScope）API Key，用于 function call；不配置则直接查天气
    DASHSCOPE_API_KEY=你的 DashScope API Key

注意：和风天气旧的公共域名（devapi / geoapi / api.qweather.com）已停用，
必须使用账号专属的 API Host。GeoAPI 路径为 /geo/v2/city/lookup。

运行示例：
    python 和风天气Function.py                  # 启动本地网页，默认显示北京，页面可搜索城市
    python 和风天气Function.py 上海             # 启动后默认显示上海
    python 和风天气Function.py --port 8080      # 指定端口
    python 和风天气Function.py --no-open        # 启动服务但不自动打开浏览器
    python 和风天气Function.py --static 北京    # 只生成静态 HTML，不启动服务
"""

import argparse
import json
import os
import re
import sys
import time
import webbrowser
from datetime import datetime
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import dashscope
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# 明确加载项目根目录的 .env 文件
load_dotenv(BASE_DIR.parent / ".env")

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "").strip()
dashscope.api_key = DASHSCOPE_API_KEY

# 调用大模型使用的模型名
DASHSCOPE_MODEL = "qwen-max"

QWEATHER_API_KEY = os.environ.get("QWEATHER_API_KEY", "").strip()
QWEATHER_JWT = os.environ.get("QWEATHER_JWT", "").strip()

# 新版 API Host 同时提供天气、GeoAPI 和空气质量接口
QWEATHER_API_HOST = os.environ.get("QWEATHER_API_HOST", "").strip().rstrip("/")
if QWEATHER_API_HOST and "://" not in QWEATHER_API_HOST:
    QWEATHER_API_HOST = "https://" + QWEATHER_API_HOST
QWEATHER_GEO_HOST = (
    os.environ.get("QWEATHER_GEO_HOST", "").strip().rstrip("/")
    or QWEATHER_API_HOST
)

# 上一次成功查询到的完整天气数据，供 function call 流程取回后渲染 HTML
_LAST_WEATHER: dict = {}

QWEATHER_ERRORS = {
    "204": "请求成功，但该地区暂无数据",
    "400": "请求参数错误",
    "401": "认证失败：API Key / JWT 无效，或与 API Host 不匹配",
    "402": "超过每日调用次数或账户余额不足",
    "403": "无权限访问该接口（订阅套餐可能不包含）",
    "404": "请求的资源不存在",
    "429": "请求过于频繁，请稍后再试",
    "500": "和风天气服务器内部错误",
}


_MISSING_CREDENTIALS_MSG = (
    "未配置和风天气凭据。请在项目根目录 .env 中添加 "
    "QWEATHER_API_HOST（控制台 → 设置 → API Host）和 QWEATHER_API_KEY。"
)


class WeatherAPIError(RuntimeError):
    """和风天气接口调用失败。"""


_WARNED_NO_LLM = False


def _warn_missing_llm() -> None:
    """未配置 DASHSCOPE_API_KEY 时只提示一次，避免每次刷新页面都刷屏。"""
    global _WARNED_NO_LLM
    if _WARNED_NO_LLM:
        return
    _WARNED_NO_LLM = True
    print("[提示] 未配置 DASHSCOPE_API_KEY，跳过 function call，直接查询天气。")


# ---------------------------------------------------------------------------
# 和风天气 API
# ---------------------------------------------------------------------------
def _qweather_get(host: str, path: str, params: dict) -> dict:
    """请求和风天气接口，统一处理认证与错误码。"""
    if not host:
        raise WeatherAPIError(_MISSING_CREDENTIALS_MSG)
    if not QWEATHER_JWT and not QWEATHER_API_KEY:
        raise WeatherAPIError(_MISSING_CREDENTIALS_MSG)

    query = {"lang": "zh", **params}
    headers = {"Accept": "application/json"}

    if QWEATHER_JWT:
        headers["Authorization"] = f"Bearer {QWEATHER_JWT}"
    else:
        # 推荐用请求头传 API Key，避免密钥出现在 URL / 日志里
        headers["X-QW-Api-Key"] = QWEATHER_API_KEY

    try:
        response = requests.get(
            f"{host}{path}", params=query, headers=headers, timeout=10
        )
    except requests.RequestException as exc:
        raise WeatherAPIError(f"网络请求失败：{exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise WeatherAPIError(
            f"和风天气返回了非 JSON 数据（HTTP {response.status_code}）"
        ) from exc

    # API Host 错误等新格式：{"error": {"status": 403, "title": "Invalid Host", ...}}
    error = data.get("error")
    if isinstance(error, dict):
        status = str(error.get("status") or response.status_code)
        title = error.get("title") or "请求失败"
        detail = error.get("detail")
        message = f"{title} - {detail}" if detail else title
        raise WeatherAPIError(f"和风天气接口错误 {status}：{message}")

    code = str(data.get("code", response.status_code))
    if code != "200":
        message = QWEATHER_ERRORS.get(code, "未知错误")
        raise WeatherAPIError(f"和风天气接口错误 {code}：{message}")

    return data


def lookup_city(location: str) -> dict:
    """用 GeoAPI 把城市名解析成和风天气的 Location ID。"""
    try:
        data = _qweather_get(
            QWEATHER_GEO_HOST,
            "/geo/v2/city/lookup",
            {"location": location, "number": 1},
        )
    except WeatherAPIError as exc:
        if "404" in str(exc):
            raise WeatherAPIError(f"没有找到城市：{location}") from exc
        raise

    locations = data.get("location") or []
    if not locations:
        raise WeatherAPIError(f"没有找到城市：{location}")
    return locations[0]


def _coord(value) -> str:
    """空气质量接口要求经纬度最多两位小数。"""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _normalize_air(data: dict):
    """把空气质量 v1 接口的 indexes 数组整理成页面需要的字段。"""
    indexes = data.get("indexes") or []
    if not indexes:
        return None

    # 国内优先 cn-mee，其他地区优先 us-epa，最后退回第一个
    index = next((item for item in indexes if item.get("code") == "cn-mee"), None)
    if index is None:
        index = next((item for item in indexes if item.get("code") == "us-epa"), None)
    if index is None:
        index = indexes[0]

    primary = index.get("primaryPollutant") or {}
    return {
        "aqi": index.get("aqiDisplay") or index.get("aqi"),
        "level": index.get("level"),
        "category": index.get("category"),
        "primary": primary.get("name"),
        "code": index.get("code"),
    }


def get_weather(city: str) -> dict:
    """查询实时天气、7 天预报和空气质量，返回结构化字典。"""
    location = lookup_city(city)
    location_id = location["id"]

    now_response = _qweather_get(
        QWEATHER_API_HOST, "/v7/weather/now", {"location": location_id}
    )
    daily_response = _qweather_get(
        QWEATHER_API_HOST, "/v7/weather/7d", {"location": location_id}
    )

    # 空气质量是独立接口，失败时不阻断主流程（旧的 /v7/air/now 已停用）
    air = None
    latitude, longitude = location.get("lat"), location.get("lon")
    if latitude and longitude:
        try:
            air = _normalize_air(
                _qweather_get(
                    QWEATHER_API_HOST,
                    f"/airquality/v1/current/{_coord(latitude)}/{_coord(longitude)}",
                    {},
                )
            )
        except WeatherAPIError:
            pass

    return {
        "city": {
            "name": location.get("name"),
            "adm1": location.get("adm1"),
            "adm2": location.get("adm2"),
            "id": location_id,
            "lat": location.get("lat"),
            "lon": location.get("lon"),
            "country": location.get("country"),
        },
        "now": now_response.get("now", {}),
        "daily": daily_response.get("daily", []),
        "air": air,
        "updateTime": now_response.get("updateTime") or daily_response.get("updateTime"),
        "fxLink": now_response.get("fxLink"),
        "unit": "celsius",
    }


def _is_fahrenheit(unit) -> bool:
    text = str(unit or "").lower()
    return "fahrenheit" in text or "华氏" in text


def _convert_temp(value, fahrenheit: bool):
    """把和风天气返回的摄氏温度转成显示温度；无法解析时原样返回。"""
    try:
        celsius = float(value)
    except (TypeError, ValueError):
        return value
    return round(celsius * 9 / 5 + 32) if fahrenheit else round(celsius)


def _summary_for_model(data: dict) -> dict:
    """给大模型看的精简天气数据（避免把整份 7 天数据塞进上下文）。"""
    now = data.get("now", {})
    fahrenheit = data.get("unit") == "fahrenheit"

    return {
        "location": data.get("city", {}).get("name"),
        "province": data.get("city", {}).get("adm1"),
        "temperature": _convert_temp(now.get("temp"), fahrenheit),
        "unit": "华氏度" if fahrenheit else "摄氏度",
        "weather": now.get("text"),
        "feels_like": _convert_temp(now.get("feelsLike"), fahrenheit),
        "humidity": now.get("humidity"),
        "wind": f'{now.get("windDir", "")}{now.get("windScale", "")}级',
        "forecast": [
            {
                "date": day.get("fxDate"),
                "weather": day.get("textDay"),
                "temp_max": _convert_temp(day.get("tempMax"), fahrenheit),
                "temp_min": _convert_temp(day.get("tempMin"), fahrenheit),
            }
            for day in data.get("daily", [])[:3]
        ],
    }


def get_current_weather(location, unit="摄氏度", store: dict | None = None):
    """Function Call 调用的天气函数，返回给大模型的 JSON 字符串。

    store 用于把完整天气数据回传给调用方；并发请求时各用各的 store，
    避免共享全局变量导致数据串台。
    """
    data = get_weather(location)
    data["unit"] = "fahrenheit" if _is_fahrenheit(unit) else "celsius"

    if store is not None:
        store.update(data)
    _LAST_WEATHER.clear()
    _LAST_WEATHER.update(data)
    return json.dumps(_summary_for_model(data), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 通义千问 Function Call
# ---------------------------------------------------------------------------
functions = [
    {
        "name": "get_current_weather",
        "description": "查询指定城市的实时天气和未来几天预报。",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市名称，例如：北京、上海、深圳",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "温度单位，默认摄氏度",
                },
            },
            "required": ["location"],
        },
    }
]


def _short(text, limit: int = 160) -> str:
    """把多行内容压成一行，便于在控制台观察。"""
    if text is None:
        return ""
    text = str(text).replace("\r", "").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def get_response(messages):
    print(f"\n[LLM] >>> 调用通义千问 model={DASHSCOPE_MODEL}，messages={len(messages)} 条")

    started = time.perf_counter()
    try:
        response = dashscope.Generation.call(
            model=DASHSCOPE_MODEL,
            messages=messages,
            functions=functions,
            result_format="message",
        )
    except Exception as exc:  # noqa: BLE001 - 演示代码，统一兜底
        print(f"[LLM] !!! 调用失败（耗时 {time.perf_counter() - started:.2f}s）：{exc}")
        return None

    elapsed = time.perf_counter() - started
    status = getattr(response, "status_code", None)
    request_id = getattr(response, "request_id", None)
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None) if usage else None
    output_tokens = getattr(usage, "output_tokens", None) if usage else None

    choices = getattr(getattr(response, "output", None), "choices", None)
    message = choices[0].message if choices else None
    function_call = getattr(message, "function_call", None) if message else None

    print(
        f"[LLM] <<< 响应 status={status} request_id={request_id} "
        f"耗时={elapsed:.2f}s tokens={input_tokens}/{output_tokens}"
    )
    if function_call:
        print(
            f"[LLM]     模型决定调用函数："
            f"{_function_call_field(function_call, 'name')}"
            f"({_function_call_field(function_call, 'arguments')})"
        )
    elif message is not None:
        print(f"[LLM]     模型直接回答：{_short(getattr(message, 'content', None))}")

    return response


def _function_call_field(function_call, key):
    try:
        return function_call[key]
    except (TypeError, KeyError):
        return getattr(function_call, key, None)


def run_conversation(query, fallback_location=None):
    """
    走一遍 function call 流程。

    返回 (大模型最终回答, 完整天气数据)。如果大模型没有触发函数调用，
    第二个返回值是 None，由调用方直接查询和风天气兜底。
    """
    messages = [{"role": "user", "content": query}]
    weather_box: dict = {}
    print(f"\n[LLM] 用户问题：{query}")

    response = get_response(messages)
    if response is None or not getattr(response, "output", None):
        print("[LLM] !!! 首次响应为空，function call 流程中止")
        raise RuntimeError("获取首次响应失败")

    message = response.output.choices[0].message
    messages.append(message)

    function_call = getattr(message, "function_call", None)
    if not function_call:
        print("[LLM] 模型没有触发函数调用，直接返回回答（本次不使用和风天气数据）")
        return getattr(message, "content", None) or "", None

    tool_name = _function_call_field(function_call, "name")
    raw_arguments = _function_call_field(function_call, "arguments") or "{}"
    arguments = json.loads(raw_arguments)
    print(f"[Tool] 调用函数 {tool_name}({arguments})")

    tool_response = get_current_weather(
        location=arguments.get("location") or fallback_location or query,
        unit=arguments.get("unit"),
        store=weather_box,
    )
    print(f"[Tool] 和风天气返回：{_short(tool_response, 220)}")
    messages.append(
        {"role": "function", "name": tool_name, "content": tool_response}
    )

    print("[LLM] 第二轮：把函数结果交回模型生成最终回答")
    response = get_response(messages)
    if response is None or not getattr(response, "output", None):
        print("[LLM] !!! 第二次响应为空，function call 流程中止")
        raise RuntimeError("获取第二次响应失败")

    message = response.output.choices[0].message
    answer = getattr(message, "content", None) or ""
    print(f"[LLM] 最终回答：{_short(answer, 220)}")
    return answer, weather_box or dict(_LAST_WEATHER)


def get_weather_with_llm(city: str):
    """优先走大模型 function call；大模型不可用时直接查询和风天气。"""
    if not QWEATHER_API_HOST or (not QWEATHER_JWT and not QWEATHER_API_KEY):
        raise WeatherAPIError(_MISSING_CREDENTIALS_MSG)

    answer = None
    weather = None

    if DASHSCOPE_API_KEY:
        print(f"[LLM] 开始处理城市：{city}")
        try:
            answer, weather = run_conversation(
                f"{city}的天气怎么样？", fallback_location=city
            )
        except WeatherAPIError:
            raise
        except Exception as exc:  # noqa: BLE001 - 大模型失败不影响天气查询
            print(f"[提示] 大模型调用失败，改为直接查询和风天气：{exc}")
    else:
        _warn_missing_llm()

    if not weather:
        # 大模型没有触发 function call 时，回答并不是基于和风天气数据，
        # 丢掉这段回答，只用真实天气数据渲染页面
        print(f"[Weather] 直接查询和风天气：{city}")
        box: dict = {}
        get_current_weather(city, store=box)
        weather = box
        answer = None

    return answer, weather


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------
def _fmt_temp(value, fahrenheit: bool) -> str:
    converted = _convert_temp(value, fahrenheit)
    if converted is None or converted == "":
        return "--"
    return str(converted)


def _text(value, fallback="--") -> str:
    if value is None or str(value).strip() == "":
        return fallback
    return html_escape(str(value))


def _render_answer(answer: str | None) -> str:
    """把大模型返回的纯文本渲染成安全的 HTML（支持 **加粗** 与换行）。"""
    if not answer or not str(answer).strip():
        return ""
    text = html_escape(str(answer).strip())
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
    return "".join(f"<p>{line}</p>" for line in paragraphs)


def _weekday_label(fx_date: str, index: int) -> str:
    if index == 0:
        return "今天"
    if index == 1:
        return "明天"
    try:
        weekday = datetime.strptime(fx_date, "%Y-%m-%d").weekday()
    except (TypeError, ValueError):
        return "—"
    return "周" + "一二三四五六日"[weekday]


def _format_date(value: str) -> str:
    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%m-%d")
    except (TypeError, ValueError):
        return _text(value)


def _format_update_time(value: str) -> str:
    if not value:
        return "--"
    # 和风天气格式：2026-12-02T22:30+08:00
    text = str(value)
    if "T" in text:
        return text.split("T", 1)[0] + " " + text.split("T", 1)[1][:5]
    return text


def _region_text(city: dict) -> str:
    parts = []
    for part in (city.get("adm1"), city.get("adm2")):
        part = (part or "").strip()
        if part and part != city.get("name") and part not in parts:
            parts.append(part)
    return " · ".join(parts)


def _theme_for_icon(icon) -> str:
    try:
        code = int(icon)
    except (TypeError, ValueError):
        return "cloudy"
    if 300 <= code < 400:
        return "rain"
    if 400 <= code < 500:
        return "snow"
    if 500 <= code < 600:
        return "fog"
    if 100 <= code <= 103 or 150 <= code <= 153:
        return "clear"
    return "cloudy"


def _emoji_for_icon(icon) -> str:
    try:
        code = int(icon)
    except (TypeError, ValueError):
        return "🌤️"
    if 100 <= code <= 103:
        return "☀️" if code == 100 else "⛅"
    if code in (150, 151, 152, 153):
        return "🌙" if code == 150 else "☁️"
    if code == 104:
        return "☁️"
    if 300 <= code < 400:
        if code in (302, 303):
            return "⛈️"
        if code in (300, 301):
            return "🌦️"
        return "🌧️"
    if 400 <= code < 500:
        return "🌨️" if code in (400, 401, 402) else "❄️"
    if 500 <= code < 600:
        return "🌫️"
    if code == 900:
        return "🔥"
    if code == 901:
        return "🧊"
    return "🌤️"


def _aqi_class(level, aqi) -> str:
    try:
        level_value = int(level)
    except (TypeError, ValueError):
        try:
            aqi_value = int(aqi)
        except (TypeError, ValueError):
            return "good"
        if aqi_value <= 50:
            level_value = 1
        elif aqi_value <= 100:
            level_value = 2
        elif aqi_value <= 150:
            level_value = 3
        else:
            level_value = 4
    if level_value <= 1:
        return "good"
    if level_value == 2:
        return "warning"
    if level_value == 3:
        return "serious"
    return "critical"


def _render_air(air) -> str:
    if not air:
        return ""
    category = _text(air.get("category"), "未知")
    aqi = _text(air.get("aqi"), "--")
    return (
        f'<div class="aqi"><span class="dot dot-{_aqi_class(air.get("level"), air.get("aqi"))}"></span>'
        f"空气 {category} · AQI {aqi}</div>"
    )


def _render_days(daily: list, fahrenheit: bool) -> tuple[str, str]:
    """返回（7 天卡片 HTML, 数据表格 HTML）。"""
    days = daily[:7]
    if not days:
        return '<p class="empty">暂无预报数据</p>', ""

    week_lows = []
    week_highs = []
    for day in days:
        try:
            week_lows.append(float(day.get("tempMin")))
            week_highs.append(float(day.get("tempMax")))
        except (TypeError, ValueError):
            pass

    week_min = min(week_lows) if week_lows else 0
    week_max = max(week_highs) if week_highs else 0
    span = week_max - week_min or 1

    cards = []
    rows = []

    for index, day in enumerate(days):
        fx_date = day.get("fxDate") or ""
        weekday = _weekday_label(fx_date, index)
        date_text = _format_date(fx_date)
        text_day = _text(day.get("textDay") or day.get("textNight"), "未知")
        emoji = _emoji_for_icon(day.get("iconDay"))
        high = _fmt_temp(day.get("tempMax"), fahrenheit)
        low = _fmt_temp(day.get("tempMin"), fahrenheit)
        wind = f'{_text(day.get("windDirDay"), "")}{_text(day.get("windScaleDay"), "")}级'
        humidity = _text(day.get("humidity"), "--")
        precip = _text(day.get("precip"), "0.0")
        sunrise = _text(day.get("sunrise"), "--")
        sunset = _text(day.get("sunset"), "--")
        degree = "°F" if fahrenheit else "°C"

        # 温度区间条：以本周最低/最高温为标尺定位每一段
        try:
            day_low = float(day.get("tempMin"))
            day_high = float(day.get("tempMax"))
            left = (day_low - week_min) / span * 100
            width = max((day_high - day_low) / span * 100, 6)
            left = max(0.0, min(left, 100.0 - width))
        except (TypeError, ValueError):
            left, width = 0.0, 100.0

        detail = (
            f"{date_text} {text_day} · {high}/{low}{degree} · {wind} · "
            f"湿度 {humidity}% · 降水 {precip}mm · 日出 {sunrise} 日落 {sunset}"
        )

        cards.append(
            f"""
            <article class="day" tabindex="0" title="{html_escape(detail)}">
              <div class="day-name"><span>{weekday}</span><span class="date">{date_text}</span></div>
              <div class="day-emoji" aria-hidden="true">{emoji}</div>
              <div class="day-text">{text_day}</div>
              <div class="temps"><span class="max">{high}°</span><span class="min">{low}°</span></div>
              <div class="range" aria-hidden="true"><span style="left:{left:.1f}%;width:{width:.1f}%"></span></div>
              <div class="day-meta">{wind}<br>湿度 {humidity}%</div>
            </article>"""
        )

        rows.append(
            f"""
              <tr>
                <td>{date_text}（{weekday}）</td>
                <td>{text_day}</td>
                <td>{_text(day.get("textNight"))}</td>
                <td>{high}{degree}</td>
                <td>{low}{degree}</td>
                <td>{wind}</td>
                <td>{humidity}%</td>
                <td>{precip} mm</td>
                <td>{sunrise} / {sunset}</td>
              </tr>"""
        )

    table = f"""
        <details class="data-table">
          <summary>查看完整数据表格</summary>
          <div class="table-wrap">
            <table>
              <caption class="sr-only">未来 7 天天气数据</caption>
              <thead>
                <tr>
                  <th scope="col">日期</th><th scope="col">白天</th><th scope="col">夜间</th>
                  <th scope="col">最高</th><th scope="col">最低</th><th scope="col">风力</th>
                  <th scope="col">湿度</th><th scope="col">降水</th><th scope="col">日出 / 日落</th>
                </tr>
              </thead>
              <tbody>{''.join(rows)}
              </tbody>
            </table>
          </div>
        </details>"""

    return "".join(cards), table


def render_html(
    weather: dict | None = None,
    city_input: str | None = None,
    error: str | None = None,
    show_search: bool = True,
    ai_answer: str | None = None,
) -> str:
    """把天气数据（或错误信息）和大模型回答渲染成完整的 HTML 页面。"""
    weather = weather or {}
    city = weather.get("city", {})
    now = weather.get("now", {})
    daily = weather.get("daily", [])
    fahrenheit = weather.get("unit") == "fahrenheit"

    city_name = _text(city.get("name") or city_input, "未知城市")
    search_value = _text((city.get("name") or city_input or "北京").strip(), "北京")
    region = _text(_region_text(city), "")
    degree = "°F" if fahrenheit else "°C"
    theme = "fog" if error else _theme_for_icon(now.get("icon"))

    temp = _fmt_temp(now.get("temp"), fahrenheit)
    feels_like = _fmt_temp(now.get("feelsLike"), fahrenheit)
    condition = _text(now.get("text"), "未知")
    emoji = _emoji_for_icon(now.get("icon"))

    today = daily[0] if daily else {}
    sunrise = _text(today.get("sunrise"), "--")
    sunset = _text(today.get("sunset"), "--")

    metrics = [
        ("体感温度", f"{feels_like}", degree),
        ("相对湿度", _text(now.get("humidity")), "%"),
        ("风向风力", f'{_text(now.get("windDir"), "")} {_text(now.get("windScale"), "")}', "级"),
        ("气压", _text(now.get("pressure")), "hPa"),
        ("能见度", _text(now.get("vis")), "km"),
        ("降水量", _text(now.get("precip"), "0.0"), "mm"),
        ("日出", sunrise, ""),
        ("日落", sunset, ""),
    ]
    metrics_html = "".join(
        f'<div class="metric"><div class="label">{label}</div>'
        f'<div class="value">{value}<span class="unit">{unit}</span></div></div>'
        for label, value, unit in metrics
    )

    days_html, table_html = _render_days(daily, fahrenheit)

    update_time = _format_update_time(weather.get("updateTime"))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    origin = weather.get("fxLink")
    if not (
        isinstance(origin, str)
        and urlparse(origin).scheme in ("http", "https")
        and urlparse(origin).netloc
    ):
        origin = "https://www.qweather.com/"

    if show_search:
        search_html = f"""
  <form class="search" method="get" action="/" role="search">
    <input type="search" name="city" value="{search_value}" placeholder="输入城市，如 上海 / Tokyo" aria-label="城市名称" autocomplete="off" maxlength="60">
    <button type="submit">查询</button>
  </form>"""
    else:
        search_html = f'<div class="search-static">当前城市：{search_value}</div>'

    answer_html = _render_answer(ai_answer)
    ai_section = ""
    if answer_html and not error:
        ai_section = f"""
  <section class="assistant glass">
    <div class="assistant-head">
      <span class="assistant-avatar" aria-hidden="true">AI</span>
      <div>
        <div class="assistant-title">AI 天气助手</div>
        <div class="assistant-sub">通义千问 · 通过 function call 调用和风天气</div>
      </div>
    </div>
    <div class="assistant-body">{answer_html}</div>
  </section>"""

    if error:
        page_title = f"{search_value} · 查询失败"
        main_sections = f"""
  <section class="hero glass error-card">
    <div class="error-eyebrow">查询失败</div>
    <h1 class="error-title">{search_value}</h1>
    <p class="error-message">{_text(error)}</p>
    <p class="error-hint">请检查城市名称拼写，或试试：北京、上海、广州、深圳、Tokyo。</p>
  </section>"""
        footer_html = (
            '数据来源：<a href="https://www.qweather.com/" target="_blank" rel="noopener">'
            f"和风天气 QWeather</a> · {generated_at}"
        )
    else:
        page_title = f"{city_name} · 天气"
        main_sections = f"""
  <section class="hero glass">
    <div class="hero-top">
      <div>
        <div class="city">{city_name}<span class="region">{region}</span></div>
        <div class="updated">数据更新于 {html_escape(update_time)}</div>
      </div>
    </div>
    <div class="hero-main">
      <div class="temp">{temp}<span class="deg">{degree}</span></div>
      <div class="cond">
        <div class="emoji" aria-hidden="true">{emoji}</div>
        <div class="text">{condition}</div>
        <div class="feels">体感 {feels_like}{degree}</div>
        {_render_air(weather.get("air"))}
      </div>
    </div>
    <div class="metrics">{metrics_html}</div>
  </section>
{ai_section}
  <section class="forecast glass">
    <div class="section-head">
      <h2>未来 7 天</h2>
      <span class="hint">悬停卡片查看每日详情</span>
    </div>
    <div class="days">{days_html}
    </div>
    {table_html}
  </section>"""
        footer_html = (
            f'数据来源：<a href="{html_escape(origin)}" target="_blank" rel="noopener">'
            f"和风天气 QWeather</a> · 生成于 {generated_at}"
        )

    search_script = """
<script>
  const searchForm = document.querySelector('.search');
  if (searchForm) {
    searchForm.addEventListener('submit', () => {
      const button = searchForm.querySelector('button');
      if (button) {
        button.disabled = true;
        button.textContent = '查询中…';
      }
    });
  }
</script>"""

    css = """
    :root {
      color-scheme: dark;
      --surface: rgba(255, 255, 255, 0.10);
      --surface-2: rgba(255, 255, 255, 0.07);
      --border: rgba(255, 255, 255, 0.16);
      --text: #f5f7fa;
      --text-2: #b8c4d4;
      --accent: #84b9f3;
      --good: #0aac23;
      --warning: #fbb315;
      --serious: #f18a59;
      --critical: #dc3c3d;
      --radius: 24px;
      --bg: linear-gradient(160deg, #0e7490 0%, #1e3a8a 48%, #312e81 100%);
      --glow: rgba(132, 185, 243, 0.28);
    }
    body.theme-clear {
      --bg: linear-gradient(160deg, #0b4f6c 0%, #1d3f8f 52%, #3b2f80 100%);
      --glow: rgba(244, 201, 107, 0.28);
      --accent: #f4c96b;
    }
    body.theme-cloudy {
      --bg: linear-gradient(160deg, #334155 0%, #263449 55%, #172033 100%);
      --glow: rgba(169, 184, 207, 0.30);
      --accent: #a9b8cf;
    }
    body.theme-rain {
      --bg: linear-gradient(160deg, #0f172a 0%, #16305c 52%, #1f2a63 100%);
      --glow: rgba(132, 185, 243, 0.32);
      --accent: #84b9f3;
    }
    body.theme-snow {
      --bg: linear-gradient(160deg, #10263a 0%, #1c3c53 52%, #27445c 100%);
      --glow: rgba(165, 243, 252, 0.26);
      --accent: #a5f3fc;
    }
    body.theme-fog {
      --bg: linear-gradient(160deg, #27313d 0%, #1c2530 55%, #111820 100%);
      --glow: rgba(203, 213, 225, 0.26);
      --accent: #cbd5e1;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--text);
      background: var(--bg) fixed;
      -webkit-font-smoothing: antialiased;
    }
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background: radial-gradient(60% 50% at 82% 0%, var(--glow), transparent 70%);
    }

    .app {
      position: relative;
      max-width: 1040px;
      margin: 0 auto;
      padding: 32px 20px 48px;
      display: grid;
      gap: 18px;
    }
    .app > * { min-width: 0; }

    .glass {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
    }

    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 16px;
      padding: 2px 2px 0;
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 8px;
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--text-2);
    }
    .brand-dot {
      width: 8px;
      height: 8px;
      align-self: center;
      border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 14px var(--accent);
    }
    .brand-sub {
      font-size: 11px;
      font-weight: 400;
      letter-spacing: 0.08em;
      color: rgba(255, 255, 255, 0.45);
    }
    .search {
      display: flex;
      align-items: center;
      gap: 8px;
      width: min(380px, 100%);
    }
    .search input {
      flex: 1;
      min-width: 0;
      padding: 11px 16px;
      color: var(--text);
      font-family: inherit;
      font-size: 14px;
      background: rgba(255, 255, 255, 0.10);
      border: 1px solid var(--border);
      border-radius: 999px;
      outline: none;
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .search input::placeholder { color: rgba(255, 255, 255, 0.45); }
    .search input:focus {
      background: rgba(255, 255, 255, 0.14);
      border-color: rgba(255, 255, 255, 0.42);
      box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.10);
    }
    .search button {
      padding: 11px 20px;
      border: 1px solid transparent;
      border-radius: 999px;
      background: var(--accent);
      color: #0b1220;
      font-family: inherit;
      font-size: 14px;
      font-weight: 650;
      white-space: nowrap;
      cursor: pointer;
      transition: filter 0.15s ease, transform 0.15s ease;
    }
    .search button:hover { filter: brightness(1.06); }
    .search button:active { transform: scale(0.98); }
    .search button:disabled { opacity: 0.7; cursor: wait; }
    .search-static { font-size: 13px; color: var(--text-2); }

    .hero { padding: 26px 30px 28px; }

    .error-card { padding: 42px 30px 46px; }
    .error-eyebrow {
      font-size: 12px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: var(--text-2);
    }
    .error-title {
      margin: 10px 0 14px;
      font-size: clamp(28px, 6vw, 44px);
      font-weight: 300;
      letter-spacing: -1px;
    }
    .error-message { margin: 0 0 10px; font-size: 16px; }
    .error-hint { margin: 0; font-size: 13px; color: var(--text-2); }

    .hero-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
    }
    .city { font-size: 26px; font-weight: 650; letter-spacing: 0.5px; }
    .region {
      margin-left: 10px;
      font-size: 13px;
      font-weight: 500;
      color: var(--text-2);
    }
    .updated { margin-top: 6px; font-size: 12.5px; color: var(--text-2); }

    .hero-main {
      display: flex;
      align-items: center;
      gap: 28px;
      flex-wrap: wrap;
      margin: 18px 0 10px;
    }
    .temp {
      display: flex;
      align-items: flex-start;
      font-size: clamp(80px, 16vw, 132px);
      font-weight: 200;
      line-height: 0.95;
      letter-spacing: -4px;
    }
    .temp .deg {
      margin: 0.16em 0 0 6px;
      font-size: 0.28em;
      font-weight: 300;
      line-height: 1;
      letter-spacing: 0;
      color: var(--text-2);
    }
    .cond { display: flex; flex-direction: column; gap: 6px; }
    .cond .emoji { font-size: 46px; line-height: 1; }
    .cond .text { font-size: 20px; font-weight: 600; }
    .cond .feels { font-size: 14px; color: var(--text-2); }

    .aqi {
      margin-top: 8px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      width: max-content;
      padding: 5px 10px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.06);
      font-size: 12.5px;
      color: var(--text-2);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
    .dot-good { background: var(--good); }
    .dot-warning { background: var(--warning); }
    .dot-serious { background: var(--serious); }
    .dot-critical { background: var(--critical); }

    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px 10px;
      margin-top: 22px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }
    .metric .label { margin-bottom: 6px; font-size: 12px; color: var(--text-2); }
    .metric .value { font-size: 17px; font-weight: 600; }
    .metric .unit {
      margin-left: 3px;
      font-size: 12px;
      font-weight: 500;
      color: var(--text-2);
    }

    .assistant { padding: 20px 26px 22px; }
    .assistant-head { display: flex; align-items: center; gap: 12px; }
    .assistant-avatar {
      display: grid;
      place-items: center;
      flex: none;
      width: 34px;
      height: 34px;
      border-radius: 12px;
      background: var(--accent);
      color: #0b1220;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }
    .assistant-title { font-size: 14px; font-weight: 650; }
    .assistant-sub { margin-top: 2px; font-size: 11.5px; color: var(--text-2); }
    .assistant-body {
      margin-top: 14px;
      font-size: 14.5px;
      line-height: 1.7;
      color: var(--text);
    }
    .assistant-body p { margin: 0 0 8px; }
    .assistant-body p:last-child { margin-bottom: 0; }
    .assistant-body strong { font-weight: 650; }

    .forecast { padding: 24px 30px 28px; }
    .section-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .section-head h2 { margin: 0; font-size: 16px; font-weight: 650; letter-spacing: 0.3px; }
    .hint { font-size: 12px; color: var(--text-2); }

    .days {
      display: grid;
      grid-template-columns: repeat(7, minmax(0, 1fr));
      gap: 10px;
    }
    .day {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 14px 12px;
      background: var(--surface-2);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 16px;
      transition: transform 0.15s ease, background 0.15s ease, border-color 0.15s ease;
    }
    .day:hover,
    .day:focus-visible {
      transform: translateY(-2px);
      background: var(--surface);
      border-color: var(--border);
      outline: none;
    }
    .day-name {
      display: flex;
      justify-content: space-between;
      gap: 6px;
      font-size: 12.5px;
      color: var(--text-2);
    }
    .day-name .date { font-variant-numeric: tabular-nums; }
    .day-emoji { font-size: 26px; line-height: 1.2; }
    .day-text { font-size: 13.5px; font-weight: 600; }
    .temps { display: flex; align-items: baseline; gap: 6px; }
    .temps .max { font-size: 18px; font-weight: 650; }
    .temps .min { font-size: 13px; color: var(--text-2); }
    .range {
      position: relative;
      height: 6px;
      margin: 2px 0;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.10);
      overflow: hidden;
    }
    .range span {
      position: absolute;
      top: 0;
      bottom: 0;
      border-radius: 4px;
      background: var(--accent);
    }
    .day-meta { margin-top: 2px; font-size: 11.5px; line-height: 1.5; color: var(--text-2); }
    .empty { margin: 0; color: var(--text-2); font-size: 13px; }

    .data-table {
      margin-top: 18px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
    }
    .data-table summary {
      cursor: pointer;
      font-size: 12.5px;
      color: var(--text-2);
    }
    .data-table summary:hover { color: var(--text); }
    .table-wrap { overflow-x: auto; }
    table {
      width: 100%;
      margin-top: 12px;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      padding: 8px 10px;
      text-align: left;
      white-space: nowrap;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    th { color: var(--text-2); font-weight: 500; }
    td { font-variant-numeric: tabular-nums; }

    footer {
      padding-top: 6px;
      text-align: center;
      font-size: 11.5px;
      color: rgba(255, 255, 255, 0.45);
    }
    footer a { color: rgba(255, 255, 255, 0.65); }

    .sr-only {
      position: absolute;
      width: 1px;
      height: 1px;
      padding: 0;
      margin: -1px;
      overflow: hidden;
      clip: rect(0, 0, 0, 0);
      white-space: nowrap;
      border: 0;
    }

    @media (max-width: 880px) {
      .days { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    }

    @media (max-width: 560px) {
      .app { padding: 18px 14px 32px; }
      .topbar { gap: 12px; }
      .search { width: 100%; }
      .hero, .forecast, .assistant { padding: 20px 18px 22px; border-radius: 20px; }
      .error-card { padding: 28px 18px 32px; }
      .hero-main { gap: 16px; }
      .temp { letter-spacing: -2px; }
      .region { display: block; margin: 4px 0 0; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .days { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    """

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<style>{css}</style>
</head>
<body class="theme-{theme}">
<main class="app">
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot" aria-hidden="true"></span>
      <span>QWeather</span>
      <span class="brand-sub">城市天气</span>
    </div>
    {search_html}
  </header>
{main_sections}

  <footer>{footer_html}</footer>
</main>
{search_script}
</body>
</html>
"""


def render_error_html(city: str, message: str) -> str:
    """查询失败时仍然保留搜索框的错误页面。"""
    return render_html(city_input=city, error=message)


def save_html(
    weather: dict,
    city_hint: str,
    show_search: bool = True,
    ai_answer: str | None = None,
) -> Path:
    """把渲染结果写入 weather_output 目录，返回文件路径。"""
    output_dir = BASE_DIR / "weather_output"
    output_dir.mkdir(exist_ok=True)

    safe_city = re.sub(r'[\\/:*?"<>|\s]+', "_", city_hint).strip("_") or "weather"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"weather_{safe_city}_{timestamp}.html"
    path.write_text(
        render_html(
            weather,
            city_input=city_hint,
            show_search=show_search,
            ai_answer=ai_answer,
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# 本地网页服务
# ---------------------------------------------------------------------------
class WeatherRequestHandler(BaseHTTPRequestHandler):
    """每个 GET /?city=城市 请求都在服务端查询天气并返回完整 HTML。"""

    default_city = "北京"

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler 的命名约定
        parsed = urlparse(self.path)

        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if parsed.path != "/":
            self.send_error(404, "Not Found")
            return

        params = parse_qs(parsed.query)
        requested = (params.get("city") or [self.default_city])[0].strip()
        city = requested or self.default_city

        try:
            # 走大模型 function call，页面同时展示模型回答和天气卡片
            answer, weather = get_weather_with_llm(city)
            page = render_html(weather, city_input=city, ai_answer=answer)
        except WeatherAPIError as exc:
            print(f"[server] 查询 {city} 失败：{exc}")
            page = render_error_html(city, str(exc))
        except Exception as exc:  # noqa: BLE001 - 单次请求失败不影响服务
            print(f"[server] 查询 {city} 时出现异常：{exc}")
            page = render_error_html(city, f"服务器内部错误：{exc}")

        body = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(f"[server] {self.command} {self.path} -> {fmt % args}")


def serve(port: int, default_city: str, open_browser: bool) -> None:
    """启动本地网页服务，默认地址 http://127.0.0.1:8000/ 。"""
    WeatherRequestHandler.default_city = default_city.strip() or "北京"

    if not QWEATHER_API_HOST or (not QWEATHER_JWT and not QWEATHER_API_KEY):
        print(f"[提示] {_MISSING_CREDENTIALS_MSG}页面查询将会失败。")

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), WeatherRequestHandler)
    except (OSError, OverflowError, ValueError) as exc:
        print(f"[提示] 端口 {port} 不可用（{exc}），改用随机端口。")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), WeatherRequestHandler)

    actual_port = httpd.server_address[1]
    query = ""
    if WeatherRequestHandler.default_city != "北京":
        query = "?city=" + quote(WeatherRequestHandler.default_city, safe="")
    url = f"http://127.0.0.1:{actual_port}/{query}"

    print(f"天气服务已启动：{url}")
    print("在页面顶部输入城市即可查询，按 Ctrl+C 停止服务。")

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 - 打开浏览器失败不影响服务
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止天气服务。")
    finally:
        httpd.server_close()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _print_weather_summary(weather: dict, answer: str | None = None) -> None:
    now = weather["now"]
    fahrenheit = weather["unit"] == "fahrenheit"
    degree = "°F" if fahrenheit else "°C"
    print(
        f"{weather['city']['name']}：{now.get('text')}，"
        f"{_fmt_temp(now.get('temp'), fahrenheit)}{degree}，"
        f"体感 {_fmt_temp(now.get('feelsLike'), fahrenheit)}{degree}"
    )
    for day in weather["daily"][:3]:
        print(
            f"  {day.get('fxDate')} {day.get('textDay')} "
            f"{_fmt_temp(day.get('tempMin'), fahrenheit)}~"
            f"{_fmt_temp(day.get('tempMax'), fahrenheit)}{degree}"
        )
    if answer:
        print(f"\n通义千问：{answer}")


def run_static(city: str, open_browser: bool) -> None:
    """原来的单次运行模式：生成一个静态 HTML 文件。"""
    try:
        answer, weather = get_weather_with_llm(city)
        path = save_html(weather, city, show_search=False, ai_answer=answer)
    except WeatherAPIError as exc:
        print(f"查询失败：{exc}")
        sys.exit(1)

    _print_weather_summary(weather, answer)
    print(f"\n已生成网页：{path}")

    if open_browser:
        try:
            webbrowser.open(path.as_uri())
        except Exception:  # noqa: BLE001 - 打开浏览器失败不影响结果
            pass


def main():
    parser = argparse.ArgumentParser(description="和风天气本地网页查询")
    parser.add_argument(
        "city", nargs="?", default="北京", help="启动时的默认城市，默认北京"
    )
    parser.add_argument("--port", type=int, default=8000, help="本地服务端口，默认 8000")
    parser.add_argument(
        "--static", action="store_true", help="只生成静态 HTML，不启动本地服务"
    )
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    if args.static:
        print(f"正在生成静态 HTML 文件（城市：{args.city}）...")
        run_static(args.city, open_browser=not args.no_open)
    else:
        print(f"正在启动本地服务（端口：{args.port}，城市：{args.city}）...")
        serve(args.port, args.city, open_browser=not args.no_open)


if __name__ == "__main__":
    main()


