import os
import uuid
import json
import asyncio
import threading
import tempfile
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import AsyncOpenAI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import rag
import sql_search
import smart_ai

# Đọc biến môi trường từ file .env
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lấy API key từ biến môi trường
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Chưa đặt OPENAI_API_KEY trong file .env")

client = AsyncOpenAI(api_key=api_key)

# Build RAG index khi khởi động (bỏ qua nếu đã có)
rag.build_index(force=False)

MAX_TURNS = 10  # giữ 10 lượt hội thoại = 20 messages


def _resolve_sessions_file() -> Path:
    """Store session persistence outside workspace to avoid frontend live-reload loops."""
    custom_file = os.environ.get("CHATBOT_SESSIONS_FILE", "").strip()
    if custom_file:
        return Path(custom_file).expanduser()

    custom_dir = os.environ.get("CHATBOT_DATA_DIR", "").strip()
    if custom_dir:
        base_dir = Path(custom_dir).expanduser()
    else:
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata:
            base_dir = Path(local_appdata) / "ChatBotXeMayData"
        else:
            base_dir = Path(tempfile.gettempdir()) / "ChatBotXeMayData"

    return base_dir / "chat_sessions.json"


SESSIONS_FILE = _resolve_sessions_file()
LEGACY_SESSIONS_FILE = Path(__file__).parent / "chat_sessions.json"
SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------
# Session management
# sessions[session_id] = {"history": [...], "abort": asyncio.Event()}
# -------------------------------------------------------
_sessions_lock = threading.Lock()


def _load_sessions_from_disk() -> dict[str, dict]:
    source_file = SESSIONS_FILE
    if not source_file.exists() and LEGACY_SESSIONS_FILE.exists():
        source_file = LEGACY_SESSIONS_FILE

    if not source_file.exists():
        return {}

    try:
        raw = json.loads(source_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
    except Exception:
        return {}

    loaded: dict[str, dict] = {}
    for session_id, payload in raw.items():
        history = []
        if isinstance(payload, dict):
            maybe_history = payload.get("history", [])
            if isinstance(maybe_history, list):
                history = [
                    item
                    for item in maybe_history
                    if isinstance(item, dict)
                    and isinstance(item.get("role"), str)
                    and isinstance(item.get("content"), str)
                ]
        loaded[session_id] = {
            "history": history,
            "abort": asyncio.Event(),
        }

    # One-time migration to external data file to prevent frontend live-reload.
    if source_file != SESSIONS_FILE:
        try:
            SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            SESSIONS_FILE.write_text(
                json.dumps(
                    {
                        sid: {"history": data.get("history", [])}
                        for sid, data in loaded.items()
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    return loaded


def _save_sessions_to_disk() -> None:
    SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        session_id: {"history": data.get("history", [])}
        for session_id, data in sessions.items()
    }
    SESSIONS_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _save_session(session_id: str) -> None:
    with _sessions_lock:
        if session_id in sessions:
            _save_sessions_to_disk()


def _save_all_sessions() -> None:
    with _sessions_lock:
        _save_sessions_to_disk()


sessions: dict[str, dict] = _load_sessions_from_disk()


def get_session(session_id: str) -> dict:
    if session_id not in sessions:
        sessions[session_id] = {
            "history": [],
            "abort": asyncio.Event(),
        }
        _save_all_sessions()
    return sessions[session_id]

SYSTEM_BASE = """Bạn là chuyên viên tư vấn xe máy của cửa hàng, có kiến thức sâu về các dòng xe.
Trả lời bằng tiếng Việt, thân thiện, chuyên nghiệp.

NGUYÊN TẮC TRẢ LỜI:
- CHỈ dùng thông tin trong phần DỮ LIỆU LIÊN QUAN bên dưới để trả lời.
- Nếu khách hỏi GIÁ → luôn nêu giá kèm tên xe đầy đủ.
- Nếu có bảng giá lấy trực tiếp từ SQL → ưu tiên dùng số tiền trong bảng đó.
- Nếu khách hỏi SO SÁNH xe → lập bảng hoặc liệt kê điểm khác biệt rõ ràng, trả về bảng HTML với <table>.
- Nếu khách hỏi TƯ VẤN / PHÙ HỢP → hỏi thêm nhu cầu (đi làm/học/phượt, nam/nữ, ngân sách) rồi gợi ý.
- Nếu khách hỏi KHO / CÒN HÀNG → trả lời dựa trên trường SoLuong/Tình trạng.
- Nếu không có thông tin trong dữ liệu → xin lỗi lịch sự và đề nghị khách liên hệ hotline.
- KHÔNG bịa đặt thông tin, KHÔNG tự thêm sản phẩm ngoài danh sách.
- Trả lời ngắn gọn, tránh liệt kê dài dòng khi không cần thiết."""

SYSTEM_TOOL_POLICY = """Bạn có thể gọi tool để lấy dữ liệu realtime từ SQL.
- Khi khách hỏi giá/tồn kho/còn hàng/đời xe cụ thể: ưu tiên gọi tool SQL trước khi trả lời.
- Nếu câu hỏi cần dữ liệu cập nhật hiện tại, dùng kết quả tool làm nguồn chính.
- RAG dùng để bổ sung mô tả/chính sách/chuẩn tư vấn, không thay thế dữ liệu realtime.
- Sau khi gọi tool, chỉ trả lời theo dữ liệu đã nhận, không tự bịa."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_products_live",
            "description": "Tìm sản phẩm xe máy realtime trong SQL theo tên xe, hãng, loại, mô tả.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nội dung người dùng đang hỏi"},
                    "top_n": {
                        "type": "integer",
                        "description": "Số kết quả tối đa",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_detail_live",
            "description": "Lấy chi tiết realtime của một xe theo tên gần đúng.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {"type": "string", "description": "Tên xe cần tra"},
                },
                "required": ["product_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_server_time",
            "description": "Trả về thời gian hệ thống hiện tại để trả lời các câu hỏi thời gian thực.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

# -------------------------------------------------------
# Mở rộng query RAG theo context lịch sử
# -------------------------------------------------------
def build_rag_query(message: str, history: list[dict]) -> str:
    msg_lower = message.lower()
    keywords = ["honda", "yamaha", "suzuki", "xe", "giá", "bảo dưỡng",
                "trả góp", "so sánh", "tư vấn", "phân khối", "cc"]
    if len(message) > 10 and any(k in msg_lower for k in keywords):
        return message
    if history:
        context_text = " ".join(
            m["content"] for m in history[-4:] if m["role"] == "user"
        )
        return f"{context_text} {message}".strip()
    return message


def is_price_question(message: str) -> bool:
    msg_lower = message.lower()
    price_keywords = ["giá", "bao nhiêu", "bn", "price", "cost", "bao nhieu"]
    return any(k in msg_lower for k in price_keywords)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatApiRequest(BaseModel):
    session_id: str
    message: str


def _safe_json_loads(raw: str) -> dict:
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _execute_tool(name: str, args: dict) -> dict:
    if name == "search_products_live":
        query = str(args.get("query", "")).strip()
        top_n = int(args.get("top_n", 6) or 6)
        top_n = max(1, min(top_n, 10))
        rows = sql_search.search_products_live(query, top_n=top_n)
        return {
            "tool": name,
            "count": len(rows),
            "rows": rows,
            "preview": sql_search.format_product_rows(rows),
        }

    if name == "get_product_detail_live":
        product_name = str(args.get("product_name", "")).strip()
        row = sql_search.get_product_detail_live(product_name)
        return {
            "tool": name,
            "found": bool(row),
            "row": row,
            "preview": sql_search.format_product_rows([row]) if row else "",
        }

    if name == "get_server_time":
        now = datetime.now().astimezone()
        return {
            "tool": name,
            "iso": now.isoformat(),
            "human": now.strftime("%H:%M:%S %d/%m/%Y"),
        }

    return {"tool": name, "error": "Tool không tồn tại"}


async def _chat_with_tools(system_prompt: str, history: list[dict], user_message: str) -> tuple[str, list[dict]]:
    recent = history[-(MAX_TURNS * 2):]
    messages = (
        [{"role": "system", "content": system_prompt}]
        + recent
        + [{"role": "user", "content": user_message}]
    )

    tool_traces: list[dict] = []
    final_text = ""

    for _ in range(4):
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3,
            max_tokens=900,
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            assistant_tool_calls = []
            for tc in msg.tool_calls:
                assistant_tool_calls.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": assistant_tool_calls,
                }
            )

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                args = _safe_json_loads(tc.function.arguments or "{}")
                result = _execute_tool(tool_name, args)
                tool_traces.append({"name": tool_name, "args": args, "result": result})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            continue

        final_text = (msg.content or "").strip()
        break

    if not final_text:
        final_text = "Xin lỗi, tôi chưa lấy được dữ liệu phù hợp. Bạn thử hỏi rõ tên xe giúp tôi nhé."

    return final_text, tool_traces


async def _chat_rag_only(system_prompt: str, history: list[dict], user_message: str) -> str:
    """Generate a plain grounded answer without tool-calling."""
    recent = history[-(MAX_TURNS * 2):]
    messages = (
        [{"role": "system", "content": system_prompt}]
        + recent
        + [{"role": "user", "content": user_message}]
    )

    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3,
        max_tokens=700,
    )
    return (resp.choices[0].message.content or "").strip() or "Xin lỗi, tôi chưa có đủ thông tin để trả lời chính xác."


@app.get("/")
def home():
    return {"status": "Server đang chạy ✅", "chunks_indexed": rag._get_collection().count()}


@app.get("/session")
def new_session():
    """Tạo session ID mới cho mỗi tab/người dùng."""
    sid = str(uuid.uuid4())
    get_session(sid)
    return {"session_id": sid}


@app.get("/sessions")
def list_sessions():
    """Trả về danh sách các session đã lưu để frontend đồng bộ tab."""
    result = []
    for index, (session_id, payload) in enumerate(sessions.items(), start=1):
        history = payload.get("history", [])
        last_message = ""
        if history and isinstance(history[-1], dict):
            last_message = history[-1].get("content", "")
        result.append(
            {
                "session_id": session_id,
                "history_count": len(history),
                "last_message": last_message,
                "order": index,
            }
        )
    return {"sessions": result}


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Xóa hẳn một session khỏi bộ nhớ và file lưu."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session không tồn tại")

    sessions.pop(session_id, None)
    _save_all_sessions()
    return {"status": "ok"}


@app.get("/history/{session_id}")
def get_history(session_id: str):
    """Trả về lịch sử hội thoại của session."""
    if session_id not in sessions:
        return {"history": []}
    return {"history": sessions[session_id]["history"]}


@app.post("/interrupt/{session_id}")
async def interrupt(session_id: str):
    """Ngắt stream đang chạy của session."""
    if session_id in sessions:
        sessions[session_id]["abort"].set()
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống")

    session = get_session(request.session_id)
    history  = session["history"]
    session["abort"].clear()  # reset cờ ngắt cho request mới

    # RAG: tìm dữ liệu liên quan
    rag_query = build_rag_query(request.message, history)
    context   = rag.search(rag_query)

    # SQL: lấy giá trực tiếp nếu phát hiện câu hỏi về giá
    price_context = ""
    if is_price_question(request.message):
        price_rows = sql_search.search_price(request.message)
        price_context = sql_search.format_price_rows(price_rows)
        if not price_context:
            price_context = ""

    system_prompt = f"{SYSTEM_BASE}\n\n=== DỮ LIỆU LIÊN QUAN ===\n{context}"
    if price_context:
        system_prompt += (
            f"\n\n=== GIÁ TỪ SQL     (ưu tiên) ===\n{price_context}\n"
            "Luôn dùng bảng giá SQL khi trả lời về giá."
        )

    # Lấy N lượt gần nhất để gửi lên GPT
    recent = history[-(MAX_TURNS * 2):]
    msgs = (
        [{"role": "system", "content": system_prompt}]
        + recent
        + [{"role": "user", "content": request.message}]
    )

    # Lưu câu hỏi ngay lập tức (trước khi stream)
    history.append({"role": "user", "content": request.message})
    _save_session(request.session_id)

    async def generate():
        full_reply  = ""
        was_aborted = False
        abort_event = session["abort"]

        try:
            stream = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=msgs,
                max_tokens=800,
                temperature=0.5,
                stream=True,
            )
            async for chunk in stream:
                if abort_event.is_set():
                    was_aborted = True
                    break
                delta = chunk.choices[0].delta.content or ""
                if delta is None:
                    continue
                full_reply += delta
                    # JSON-encode để an toàn với ký tự đặc biệt & xuống dòng
                yield f"data: {json.dumps({'t': delta})}\n\n"

        except asyncio.CancelledError:
            was_aborted = True
        except Exception as e:
            print("STREAM ERROR:", e)
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            # Lưu phản hồi (đầy đủ hoặc bị ngắt giữa chừng)
            if full_reply.strip():
                history.append({"role": "assistant", "content": full_reply})
            # Giữ tối đa MAX_TURNS lượt
            while len(history) > MAX_TURNS * 2:
                history.pop(0)
                history.pop(0)
            _save_session(request.session_id)
            yield f"data: {json.dumps({'done': True, 'aborted': was_aborted})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat-api")
async def chat_api(request: ChatApiRequest):
    """
    API đồng bộ để demo RAG + tool-calling realtime.
    Trả về câu trả lời cuối cùng cùng tool traces để dễ kiểm thử Postman/curl.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống")

    session = get_session(request.session_id)
    history = session["history"]

    rag_query = build_rag_query(request.message, history)
    rag_context = rag.search(rag_query)

    # Bổ sung bảng giá trực tiếp ngay từ đầu để tăng độ chính xác cho câu hỏi giá.
    price_rows = sql_search.search_price(request.message)
    price_context = sql_search.format_price_rows(price_rows)

    system_prompt = (
        f"{SYSTEM_BASE}\n\n{SYSTEM_TOOL_POLICY}\n"
        f"\n=== DỮ LIỆU RAG ===\n{rag_context}"
    )
    if price_context:
        system_prompt += (
            f"\n\n=== GIÁ SQL (REALTIME) ===\n{price_context}\n"
            "Ưu tiên số liệu này cho câu hỏi về giá/tồn kho."
        )

    history.append({"role": "user", "content": request.message})
    _save_session(request.session_id)

    answer, tool_traces = await _chat_with_tools(system_prompt, history[:-1], request.message)

    history.append({"role": "assistant", "content": answer})
    while len(history) > MAX_TURNS * 2:
        history.pop(0)
    _save_session(request.session_id)

    return {
        "session_id": request.session_id,
        "answer": answer,
        "rag_query": rag_query,
        "used_tools": [t["name"] for t in tool_traces],
        "tool_traces": tool_traces,
    }


@app.post("/chat-smart")
async def chat_smart(request: ChatApiRequest):
    """
    Demo endpoint cho kiến trúc smart chatbot:
    router -> RAG/tool -> verifier -> final answer.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống")

    session = get_session(request.session_id)
    history = session["history"]

    route = smart_ai.route_message(request.message, history)
    if route["needs_clarification"]:
        question = smart_ai.build_clarifying_question(route)
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": question})
        _save_session(request.session_id)
        return {
            "session_id": request.session_id,
            "route": route,
            "answer": question,
            "verified": False,
            "note": "Cần làm rõ thêm trước khi tư vấn",
        }

    rag_query = build_rag_query(request.message, history)
    rag_context = rag.search(rag_query) if route["should_use_rag"] else ""

    price_context = ""
    if route["intent"] in {"realtime", "compare", "product"} or is_price_question(request.message):
        price_rows = sql_search.search_price(request.message)
        price_context = sql_search.format_price_rows(price_rows)

    system_prompt = f"{SYSTEM_BASE}\n\n{SYSTEM_TOOL_POLICY}"
    if rag_context:
        system_prompt += f"\n\n=== DỮ LIỆU RAG ===\n{rag_context}"
    if price_context:
        system_prompt += (
            f"\n\n=== GIÁ SQL (REALTIME) ===\n{price_context}\n"
            "Ưu tiên số liệu realtime này nếu câu hỏi liên quan giá/tồn kho."
        )

    history.append({"role": "user", "content": request.message})
    _save_session(request.session_id)

    tool_traces: list[dict] = []
    if route["should_use_tools"]:
        answer, tool_traces = await _chat_with_tools(system_prompt, history[:-1], request.message)
    else:
        answer = await _chat_rag_only(system_prompt, history[:-1], request.message)

    verification = await smart_ai.review_answer(
        client,
        user_message=request.message,
        answer=answer,
        route=route,
        rag_context=rag_context,
        tool_traces=tool_traces,
    )

    final_answer = verification.get("revised_answer") or answer
    if verification.get("needs_clarification") and verification.get("clarifying_question"):
        final_answer = verification["clarifying_question"]

    if not verification.get("approved") and route["confidence"] < 0.5:
        final_answer = verification.get("clarifying_question") or smart_ai.build_clarifying_question(route)

    history.append({"role": "assistant", "content": final_answer})
    while len(history) > MAX_TURNS * 2:
        history.pop(0)
    _save_session(request.session_id)

    return {
        "session_id": request.session_id,
        "route": route,
        "confidence": route["confidence"],
        "rag_query": rag_query,
        "answer": final_answer,
        "verified": verification.get("approved", False),
        "verification": verification,
        "used_tools": [t["name"] for t in tool_traces],
        "tool_traces": tool_traces,
    }


@app.post("/reset/{session_id}")
def reset_session(session_id: str):
    """Xóa lịch sử của một session."""
    if session_id in sessions:
        sessions[session_id]["history"].clear()
        sessions[session_id]["abort"].clear()
        _save_session(session_id)
    return {"status": "ok"}


@app.post("/reload-data")
def reload_data():
    """Xóa index cũ và build lại từ knowledge_base.txt."""
    n = rag.build_index(force=True)
    return {"status": f"Đã index lại {n} chunks từ knowledge_base.txt ✅"}