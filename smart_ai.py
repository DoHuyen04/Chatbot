"""Smart orchestration helpers for intent routing, confidence scoring, and answer verification."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


INTENT_KEYWORDS = {
    "realtime": ["giá", "bao nhiêu", "tồn kho", "còn hàng", "hết hàng", "khuyến mãi", "update", "hiện tại"],
    "compare": ["so sánh", "khác nhau", "nên chọn", "đối chiếu", "chọn giữa"],
    "consult": ["tư vấn", "phù hợp", "nên mua", "gợi ý", "mình nên", "đi làm", "đi học", "phượt"],
    "faq": ["bảo hành", "trả góp", "phí", "thủ tục", "hotline", "giờ mở cửa", "địa chỉ"],
    "product": ["honda", "yamaha", "suzuki", "kawasaki", "xe máy", "xe tay ga", "xe số", "xe côn"],
}


CLARIFYING_FIELDS = {
    "consult": ["ngân sách", "mục đích dùng", "chiều cao", "ưu tiên xe ga hay xe số"],
    "compare": ["2 mẫu xe cụ thể"],
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _count_matches(text: str, keywords: List[str]) -> int:
    return sum(1 for kw in keywords if kw in text)


def route_message(message: str, history: List[dict] | None = None) -> Dict[str, Any]:
    """Classify intent and estimate how strongly the message matches that intent."""
    text = _normalize(message)
    scores = {intent: _count_matches(text, keywords) for intent, keywords in INTENT_KEYWORDS.items()}

    # Basic context boost if user continues a prior product discussion.
    if history:
        last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        last_text = _normalize(last_user)
        if any(kw in last_text for kw in INTENT_KEYWORDS["product"]):
            scores["product"] += 1
            scores["realtime"] += 1

    best_intent = max(scores, key=scores.get)
    best_score = scores[best_intent]
    second_score = max(v for k, v in scores.items() if k != best_intent) if len(scores) > 1 else 0

    confidence = 0.25
    if best_score > 0:
        confidence = min(0.95, 0.45 + 0.18 * best_score + (0.10 if best_score > second_score else 0))

    if best_intent == "product" and any(k in text for k in INTENT_KEYWORDS["realtime"]):
        best_intent = "realtime"
        confidence = min(0.95, confidence + 0.08)

    should_use_tools = best_intent in {"realtime", "compare", "consult", "product"}
    should_use_rag = best_intent in {"faq", "compare", "consult", "product", "realtime"}
    needs_clarification = best_intent == "consult" and confidence < 0.62

    missing = CLARIFYING_FIELDS.get(best_intent, []) if needs_clarification else []

    return {
        "intent": best_intent,
        "confidence": round(confidence, 2),
        "scores": scores,
        "should_use_tools": should_use_tools,
        "should_use_rag": should_use_rag,
        "needs_clarification": needs_clarification,
        "missing_info": missing,
    }


def build_clarifying_question(route: Dict[str, Any]) -> str:
    """Create a short follow-up question when the intent is consultative and data is missing."""
    intent = route.get("intent")
    if intent == "consult":
        return "Để tư vấn đúng, bạn cho mình biết ngân sách và nhu cầu chính: đi làm, đi học hay đi phố?"
    if intent == "compare":
        return "Bạn muốn mình so sánh giữa 2 mẫu xe cụ thể nào?"
    return "Bạn có thể nói rõ hơn nhu cầu của mình được không?"


async def review_answer(
    client,
    *,
    user_message: str,
    answer: str,
    route: Dict[str, Any],
    rag_context: str,
    tool_traces: List[dict],
) -> Dict[str, Any]:
    """Verify whether the answer is grounded and aligned to the detected intent."""
    tool_summary = json.dumps(tool_traces, ensure_ascii=False, indent=2)
    prompt = f"""Bạn là bộ kiểm tra chất lượng cho chatbot bán xe máy.
Hãy đánh giá câu trả lời dựa trên dữ liệu đã cung cấp.

QUY TẮC:
- Nếu câu trả lời không bám vào dữ liệu RAG/tool thì gắn approved=false.
- Nếu câu trả lời thiếu nguồn realtime cho câu hỏi giá/tồn kho thì gắn approved=false.
- Nếu phát hiện mơ hồ hoặc thiếu dữ kiện, yêu cầu hỏi lại người dùng.
- Nếu ổn, để revised_answer trống.

Trả về JSON thuần theo schema:
{{
  "approved": true/false,
  "confidence": 0-1,
  "reason": "ngắn gọn",
  "needs_clarification": true/false,
  "clarifying_question": "...",
  "revised_answer": "..."
}}

INTENT: {json.dumps(route, ensure_ascii=False)}
USER: {user_message}
ANSWER: {answer}
RAG_CONTEXT: {rag_context}
TOOL_TRACES: {tool_summary}
"""

    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Chỉ trả về JSON hợp lệ, không thêm văn bản ngoài JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=400,
    )

    raw = (resp.choices[0].message.content or "").strip()
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("verifier did not return an object")
    except Exception:
        data = {
            "approved": False,
            "confidence": 0.2,
            "reason": "Verifier trả về dữ liệu không hợp lệ",
            "needs_clarification": False,
            "clarifying_question": "Bạn cho mình thêm chi tiết để mình kiểm tra lại thông tin nhé.",
            "revised_answer": "",
        }

    data.setdefault("approved", False)
    data.setdefault("confidence", 0.0)
    data.setdefault("reason", "")
    data.setdefault("needs_clarification", False)
    data.setdefault("clarifying_question", "")
    data.setdefault("revised_answer", "")
    return data


def build_eval_suite() -> List[Dict[str, str]]:
    """Small built-in eval set to inspect router behavior quickly."""
    return [
        {"id": "e1", "message": "Honda SH bao nhiêu tiền?"},
        {"id": "e2", "message": "Xe nào phù hợp đi làm trong thành phố?"},
        {"id": "e3", "message": "So sánh Vision và Lead"},
        {"id": "e4", "message": "Cửa hàng có còn hàng không?"},
        {"id": "e5", "message": "Chính sách trả góp thế nào?"},
    ]
