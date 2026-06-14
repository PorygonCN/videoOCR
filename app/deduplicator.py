import difflib
import re


def clean_text(text: str) -> str:
    """清理识别文本：去除多余空白、无意义符号"""
    text = text.strip()
    # 合并连续空白为单个空格
    text = re.sub(r'\s+', ' ', text)
    return text


def is_duplicate(new_text: str, existing_texts: list, threshold: float = 0.85) -> bool:
    """
    判断 new_text 是否与 existing_texts 中任意一条高度相似。
    使用 difflib.SequenceMatcher 计算相似度。
    """
    if not new_text.strip():
        return True  # 空文本直接忽略
    for existing in existing_texts:
        ratio = difflib.SequenceMatcher(None, new_text, existing).ratio()
        if ratio >= threshold:
            return True
    return False


def deduplicate_texts(texts: list, threshold: float = 0.85) -> list:
    """
    对文本列表进行去重，保留第一次出现的独特内容。
    返回去重后的文本列表（保留原始顺序）。
    """
    unique_texts = []
    for text in texts:
        cleaned = clean_text(text)
        if not cleaned:
            continue
        if not is_duplicate(cleaned, unique_texts, threshold):
            unique_texts.append(cleaned)
    return unique_texts


def format_output(unique_texts: list, include_index: bool = True) -> str:
    """将去重后的文本格式化为可读字符串"""
    if not unique_texts:
        return "未识别到任何文字内容。"
    lines = []
    for i, text in enumerate(unique_texts, 1):
        if include_index:
            lines.append(f"[{i}] {text}")
        else:
            lines.append(text)
    return "\n".join(lines)
