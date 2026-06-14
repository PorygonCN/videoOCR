"""
后处理脚本 #1：固定内容去重 + 高频词剥离 + 相似行合并

适用于格式一致、大量重复内容的 OCR 结果（如课件录屏、会议纪要等）。

处理逻辑：
1. 固定内容去重：移除整条都是固定格式的文本（页码、时间戳、纯数字等），
   同时从文本中剥离匹配的固定前缀/后缀（如"第X页"）
2. 高频词剥离：按空格分词，找出在多行中反复出现的词语，
   从每行中移除该词（保留其余内容），而非删掉整行
3. 相似行合并（可选）：合并内容高度相似的文本行
"""

import re
from collections import Counter
import difflib

# ── 脚本元信息 ──
NAME = "固定内容 + 高频词剥离"
DESCRIPTION = "移除固定内容，从每行剥离反复出现的高频词（如每页相同的标题/Logo），可选合并相似行"

# ── 可调参数定义（前端会自动渲染对应的输入控件）──
PARAMS = [
    {
        "key": "freq_threshold",
        "label": "高频词出现比例",
        "type": "float",
        "default": 0.5,
        "min": 0.1,
        "max": 1.0,
        "step": 0.05,
        "help": "一个词在超过该比例的行中出现时，视为高频词并从每行中剥离",
    },
    {
        "key": "min_token_length",
        "label": "最短词长",
        "type": "int",
        "default": 2,
        "min": 1,
        "max": 10,
        "help": "短于此长度的词不计入高频词统计",
    },
    {
        "key": "merge_similar",
        "label": "合并相似行",
        "type": "bool",
        "default": True,
        "help": "剥离高频词后，内容高度相似的行也进行合并去重",
    },
    {
        "key": "similarity_threshold",
        "label": "相似度阈值",
        "type": "float",
        "default": 0.75,
        "min": 0.3,
        "max": 1.0,
        "step": 0.05,
        "help": "两条文本相似度超过此值时合并（仅当「合并相似行」开启时生效）",
    },
    {
        "key": "remove_fixed",
        "label": "移除固定内容",
        "type": "bool",
        "default": True,
        "help": "移除页码、时间戳、纯数字等固定格式文本",
    },
]


# ── 整条移除的固定内容匹配规则（必须整条匹配，而非仅匹配前缀）──
FULL_LINE_PATTERNS = [
    # 页码：第X页、1/N、- 1 - 等
    r"^第\s*\d+\s*[页頁]\s*$",
    r"^\d+\s*/\s*\d+$",
    r"^[-—]\s*\d+\s*[-—]$",
    r"^P\s*\d+$",
    r"^page\s*\d+$",
    # 时间戳
    r"^\d{1,2}:\d{2}(:\d{2})?$",
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}\s*\d{0,2}:?\d{0,2}$",
    # 纯数字/符号
    r"^[\d\s,./:;\-—]+$",
    # 短横线分隔线
    r"^[-—–·•]+$",
]

# ── 可剥离的前缀/后缀模式（从文本中去掉这些部分，保留剩余内容）──
STRIPPABLE_PATTERNS = [
    # 前缀：第X页
    r"^第\s*\d+\s*[页頁]\s*",
    # 前缀：P1、Page 1
    r"^[Pp]age?\s*\d+\s*",
    # 前缀：纯时间戳
    r"^\d{1,2}:\d{2}(:\d{2})?\s*",
    # 后缀：页码
    r"\s*第\s*\d+\s*[页頁]$",
    r"\s*\d+\s*/\s*\d+$",
    # 常见水印
    r"^(仅供|内部|机密|confidential|watermark)\s*",
]

_full_line_regex = re.compile("|".join(FULL_LINE_PATTERNS), re.IGNORECASE)
_strippable_regex = re.compile("|".join(STRIPPABLE_PATTERNS), re.IGNORECASE)


def _is_fixed_content(text: str) -> bool:
    """判断文本是否整体为固定/无意义内容（整条可删除）"""
    stripped = text.strip()
    if not stripped:
        return True
    # 太短（1-2个字符且非中文）
    if len(stripped) <= 2 and not re.search(r'[\u4e00-\u9fff]', stripped):
        return True
    # 整条匹配固定模式
    if _full_line_regex.match(stripped) and len(_full_line_regex.match(stripped).group()) == len(stripped):
        return True
    return False


def _strip_fixed_parts(text: str) -> str:
    """从文本中剥离固定前缀/后缀，保留核心内容"""
    result = text
    for _ in range(3):  # 最多剥3层
        new = _strippable_regex.sub("", result).strip()
        if new == result:
            break
        result = new
    return result


def _tokenize(text: str) -> list:
    """
    按空格分词，同时处理 CJK 标点。
    对于无空格的连续中文，整体作为一个 token。
    """
    tokens = []
    for part in text.split():
        # 按常见标点进一步拆分（OCR 可能不带空格）
        sub_parts = re.split(r'([，。、；：！？\-—·•]+)', part)
        for sp in sub_parts:
            sp = sp.strip()
            if sp and not re.match(r'^[，。、；：！？\-—·•]+$', sp):
                tokens.append(sp)
    return tokens


def _text_similarity(a: str, b: str) -> float:
    """计算两条文本的相似度（基于 SequenceMatcher，0~1）"""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _normalize_text(text: str) -> str:
    """归一化文本：去空白、转小写，用于相似度比较"""
    return re.sub(r'\s+', '', text).lower()


def _find_high_freq_tokens(texts: list, freq_threshold: float, min_len: int) -> set:
    """
    找出高频词：在超过 freq_threshold 比例的行中出现的 token。
    先精确匹配统计，再用模糊匹配扩展（处理 OCR 略有差异的情况）。
    """
    total = len(texts)
    if total == 0:
        return set()

    # 对每行文本分词
    text_tokens_list = [_tokenize(t) for t in texts]

    # 统计每个 token 出现在多少行中（精确匹配）
    token_doc_count = Counter()
    for tokens in text_tokens_list:
        token_doc_count.update(set(tokens))

    # 找出精确高频词
    high_freq = set()
    for token, count in token_doc_count.items():
        if len(token) >= min_len and count / total >= freq_threshold:
            high_freq.add(token)

    if not high_freq:
        return set()

    # 模糊扩展：与已知高频词相似的 token 也视为高频
    # （处理 OCR 同一短语略有差异的情况，如 "第三章" vs "第 三章"）
    expanded = set()
    for token, count in token_doc_count.items():
        if token in high_freq or len(token) < min_len:
            continue
        # 只对出现次数 >= 2 的 token 做模糊比较（加速）
        if count < 2:
            continue
        for hf in high_freq:
            if _text_similarity(token, hf) >= 0.8:
                expanded.add(token)
                break

    high_freq |= expanded
    return high_freq


def _strip_high_freq_from_text(text: str, high_freq_tokens: set) -> str:
    """
    从文本中移除高频词，保留剩余内容。
    按词长降序替换，优先移除长词避免误切。
    """
    result = text
    for token in sorted(high_freq_tokens, key=len, reverse=True):
        result = result.replace(token, "")

    # 清理残余：多余空白、行首行尾标点碎片
    result = re.sub(r'\s+', ' ', result).strip()
    result = re.sub(r'^[，。、；：！？\-—·•\s]+', '', result)
    result = re.sub(r'[，。、；：！？\-—·•\s]+$', '', result)
    # 连续标点压缩（如 "，。" → 保留后一个）
    result = re.sub(r'[，。、；：！？\-—·•]{2,}', lambda m: m.group()[-1], result)

    return result.strip()


def process(texts: list, params: dict = None) -> list:
    """
    主处理函数。
    texts:  输入文本列表（已去重）
    params: 参数字典
    返回:   处理后的文本列表
    """
    params = params or {}
    freq_threshold = float(params.get("freq_threshold", 0.5))
    min_token_length = int(params.get("min_token_length", 2))
    merge_similar = params.get("merge_similar", True)
    similarity_threshold = float(params.get("similarity_threshold", 0.75))
    remove_fixed = params.get("remove_fixed", True)

    if not texts:
        return texts

    # ── 第一步：移除/剥离固定内容 ──
    if remove_fixed:
        result_after_fixed = []
        for t in texts:
            if _is_fixed_content(t):
                continue  # 整条删除
            # 尝试剥离固定前缀/后缀
            stripped = _strip_fixed_parts(t)
            if stripped:
                result_after_fixed.append(stripped)
        removed_fixed = len(texts) - len(result_after_fixed)
        print(f"  [后处理] 固定内容去重：移除 {removed_fixed} 条")
        texts = result_after_fixed

    if not texts:
        return texts

    # ── 第二步：高频词剥离 ──
    # 找出在多行中反复出现的词，从每行中移除（保留其余内容）
    high_freq_tokens = _find_high_freq_tokens(texts, freq_threshold, min_token_length)

    if high_freq_tokens:
        # 展示找到的高频词（截断展示，避免日志太长）
        sample = sorted(high_freq_tokens, key=len, reverse=True)[:10]
        sample_str = "、".join(f'"{w}"' for w in sample)
        if len(high_freq_tokens) > 10:
            sample_str += f" 等 {len(high_freq_tokens)} 个"
        print(f"  [后处理] 发现高频词：{sample_str}")

        result_after_strip = []
        removed_empty = 0
        for t in texts:
            stripped = _strip_high_freq_from_text(t, high_freq_tokens)
            if stripped and len(stripped) >= 2:
                result_after_strip.append(stripped)
            else:
                removed_empty += 1

        print(f"  [后处理] 高频词剥离：{removed_empty} 条剥离后为空已移除，保留 {len(result_after_strip)} 条")
        texts = result_after_strip
    else:
        print(f"  [后处理] 未发现高频词（阈值 {freq_threshold}）")

    if not texts:
        return texts

    # ── 第三步：相似行合并（可选）──
    if not merge_similar:
        return texts

    print(f"  [后处理] 相似行合并：阈值={similarity_threshold}")

    kept = []  # 已保留的文本 (text, text_norm)
    result = []
    removed_by_sim = 0

    for text in texts:
        text_norm = _normalize_text(text)

        # 在已保留的文本中查找最相似的
        best_match_idx = -1
        best_sim = 0.0

        for j in range(len(kept)):
            kept_text, kept_text_norm = kept[j]
            # 长度差异太大直接跳过
            len_a, len_b = len(text_norm), len(kept_text_norm)
            if len_a == 0 or len_b == 0:
                continue
            if max(len_a, len_b) / min(len_a, len_b) > 2.0:
                continue
            sim = _text_similarity(text_norm, kept_text_norm)
            if sim > best_sim:
                best_sim = sim
                best_match_idx = j

        if best_sim >= similarity_threshold:
            removed_by_sim += 1
            # 默认保留最长条
            if len(text) > len(kept[best_match_idx][0]):
                kept[best_match_idx] = (text, text_norm)
                result[best_match_idx] = text
        else:
            kept.append((text, text_norm))
            result.append(text)

    print(f"  [后处理] 相似行合并：移除 {removed_by_sim} 条，保留 {len(result)} 条")

    return result
