import io
import re
from PIL import Image

REFUSAL_PATTERNS = re.compile(
    r"(as an ai language model|i cannot fulfill this request|i'm sorry, but i cannot|"
    r"i apologize, but i am unable|it is important to remember that|against my ethical guidelines|"
    r"\bfirmirin\b)",
    re.IGNORECASE,
)

SLOP_PATTERNS = re.compile(
    r"(shivers down (his|her|their) spine|breath (hitching|catching)|"
    r"pupils (blown wide|dilated)|barely above a whisper|jaw (clenched|working)|"
    r"\bnobody (has|just)\b|a testament to|unspoken understanding|"
    r"ministrations|let's delve into)",
    re.IGNORECASE,
)

def is_clean_text(text: str, filter_slop: bool = False) -> bool:
    if not text or len(text.strip()) < 40:
        return False
    if REFUSAL_PATTERNS.search(text):
        return False
    if filter_slop and SLOP_PATTERNS.search(text):
        return False
    return True

def encode_images_to_jpeg(row: dict, max_dim: int = 1024) -> list[bytes]:
    raw_imgs = []
    if "images" in row and isinstance(row["images"], list):
        raw_imgs = row["images"]
    elif "image" in row and row["image"] is not None:
        raw_imgs = [row["image"]]

    encoded = []
    for img in raw_imgs:
        try:
            if isinstance(img, dict) and "bytes" in img and img["bytes"]:
                pil_img = Image.open(io.BytesIO(img["bytes"]))
            elif isinstance(img, Image.Image):
                pil_img = img
            else:
                continue

            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            if max(pil_img.size) > max_dim:
                pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            encoded.append(buf.getvalue())
        except Exception:
            continue
    return encoded

def normalize_row(row: dict) -> tuple[list[dict], list[bytes]] | None:
    images = encode_images_to_jpeg(row)

    # 0. HuggingFaceM4/the_cauldron: {"texts": [{"user": "...", "assistant": "..."}]}
    if "texts" in row and isinstance(row["texts"], list):
        turns = []
        for pair in row["texts"]:
            if isinstance(pair, dict):
                u = str(pair.get("user", "")).strip()
                a = str(pair.get("assistant", "")).strip()
                if u:
                    turns.append({"role": "user", "content": u})
                if a:
                    turns.append({"role": "assistant", "content": a})
        return (turns, images) if len(turns) >= 2 else None

    # 1. OpenAI / HuggingFace messages format (also covers olmOCR-mix)
    if "messages" in row and isinstance(row["messages"], list):
        turns = []
        for m in row["messages"]:
            role = "assistant" if m.get("role") in ("assistant", "gpt", "model") else m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                content = "\n".join(text_parts)
            content = str(content).strip()
            if role in ("system", "user", "assistant") and content:
                turns.append({"role": role, "content": content})
        return (turns, images) if len(turns) >= 2 else None

    # 2. ShareGPT / conversations format
    if "conversations" in row and isinstance(row["conversations"], list):
        turns = []
        for c in row["conversations"]:
            src = c.get("from", "")
            role = "system" if src == "system" else ("assistant" if src in ("gpt", "assistant", "bot") else "user")
            val = str(c.get("value", "")).strip()
            if val:
                turns.append({"role": role, "content": val})
        return (turns, images) if len(turns) >= 2 else None

    # 3. Glaive function-calling format: {'system': ..., 'chat': 'USER: ... ASSISTANT: ...'}
    if "chat" in row and isinstance(row["chat"], str):
        turns = []
        sys_txt = str(row.get("system", "")).strip()
        if sys_txt:
            turns.append({"role": "system", "content": sys_txt})
        parts = re.split(r"\b(USER|ASSISTANT|FUNCTION RESPONSE):\s*", row["chat"])
        for idx in range(1, len(parts) - 1, 2):
            tag, body = parts[idx], parts[idx + 1].replace("<|endoftext|>", "").strip()
            if body:
                role = "assistant" if tag == "ASSISTANT" else "user"
                turns.append({"role": role, "content": body})
        return (turns, images) if len(turns) >= 2 else None

    # 4. APIGen function-calling format: {'query': ..., 'tools': ..., 'answers': ...}
    if "query" in row and "tools" in row and "answers" in row:
        user_msg = f"Available Tools:\n{row['tools']}\n\nUser Request: {row['query']}".strip()
        ans = str(row["answers"]).strip()
        if user_msg and ans:
            return ([{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans}], images)

    # 5. DPO / Preference format (chosen)
    if "chosen" in row:
        chosen = row["chosen"]
        if isinstance(chosen, list):
            return normalize_row({"messages": chosen, "images": row.get("images", [])})
        if isinstance(chosen, str) and "prompt" in row:
            return ([{"role": "user", "content": str(row["prompt"]).strip()}, {"role": "assistant", "content": chosen.strip()}], images)

    # 6. WritingPrompts format: {'prompt': ..., 'story': ...}
    if "prompt" in row and "story" in row:
        p, s = str(row["prompt"]).strip(), str(row["story"]).strip()
        if p and s:
            return ([{"role": "user", "content": p}, {"role": "assistant", "content": s}], images)

    # 7. IFEval-like format: {'prompt': ..., 'response': ...}
    if "prompt" in row and "response" in row:
        p, r = str(row["prompt"]).strip(), str(row["response"]).strip()
        if p and r:
            return ([{"role": "user", "content": p}, {"role": "assistant", "content": r}], images)

    # 8. Instruction / Input / Output format
    if "instruction" in row and ("output" in row or "response" in row):
        user_msg = str(row["instruction"]).strip()
        if row.get("input"):
            user_msg += f"\n\n{str(row['input']).strip()}"
        ans = str(row.get("output") or row.get("response", "")).strip()
        if user_msg and ans:
            return ([{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans}], images)

    # 9. HotpotQA format: {'question': ..., 'answer': ..., 'context': {'sentences': [...]}}
    if "question" in row and "answer" in row:
        q = str(row["question"]).strip()
        ans = str(row["answer"]).strip()
        ctx_raw = row.get("context", "")
        if isinstance(ctx_raw, dict) and "sentences" in ctx_raw:
            ctx = "\n".join(" ".join(s) for s in ctx_raw["sentences"])
        else:
            ctx = str(ctx_raw).strip()
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else q
        if q and ans:
            return ([{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}], images)

    # 10. SQuAD format: {'question': ..., 'answers': {'text': [...]}}
    if "question" in row and "answers" in row:
        q = str(row["question"]).strip()
        ctx = str(row.get("context", "")).strip()
        ans_obj = row["answers"]
        ans = ans_obj["text"][0] if isinstance(ans_obj, dict) and ans_obj.get("text") else str(ans_obj)
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else q
        return ([{"role": "user", "content": prompt}, {"role": "assistant", "content": str(ans).strip()}], images)

    # 11. paraloq/json_data_extraction: {'schema': ..., 'text': ..., 'item': ...}
    if "schema" in row and "text" in row and "item" in row:
        user_msg = f"Extract JSON matching this schema:\n{row['schema']}\n\nDocument:\n{row['text']}".strip()
        ans = str(row["item"]).strip()
        if user_msg and ans:
            return ([{"role": "user", "content": user_msg}, {"role": "assistant", "content": ans}], images)

    # 12. qiaojin/PubMedQA: {'question': ..., 'context': {'contexts': [...]}, 'long_answer': ...}
    if "question" in row and "long_answer" in row:
        q = str(row["question"]).strip()
        ctx_raw = row.get("context", {})
        ctx = "\n".join(ctx_raw["contexts"]) if isinstance(ctx_raw, dict) and "contexts" in ctx_raw else str(ctx_raw)
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}".strip()
        ans = str(row["long_answer"]).strip()
        if q and ans:
            return ([{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}], images)

    # 13. allenai/sciq: {'question': ..., 'correct_answer': ..., 'support': ...}
    if "question" in row and "correct_answer" in row:
        q = str(row["question"]).strip()
        sup = str(row.get("support", "")).strip()
        prompt = f"Context:\n{sup}\n\nQuestion: {q}" if sup else q
        ans = str(row["correct_answer"]).strip()
        if q and ans:
            return ([{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}], images)

    return None
