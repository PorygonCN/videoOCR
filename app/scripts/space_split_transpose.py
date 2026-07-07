"""
后处理脚本 #2：空格分列 + 行列转置

将每行文本按分隔符拆分成多列，构成二维表格后进行行列互转（转置），
再把转置后的每一行重新拼接为文本返回。

典型场景：OCR 识别出的表格内容是按行排列的，转置后按列排列更易阅读，
或需要将「横向数据」变为「纵向数据」以便后续导入 Excel 等工具。

示例：
  输入（每行按空格分列）:
    姓名 年龄 性别
    张三 25  男
    李四 30  女

  转置后输出:
    姓名 张三 李四
    年龄 25 30
    性别 男 女
"""

# ── 脚本元信息 ──
NAME = "空格分列 + 行列转置"
DESCRIPTION = "每行按分隔符拆分成列，行列互转后重新输出（类似 Excel 转置）"

# ── 可调参数定义（前端会自动渲染对应的输入控件）──
PARAMS = [
    {
        "key": "delimiter",
        "label": "分列分隔符",
        "type": "select",
        "default": "space",
        "options": [
            {"value": "space", "label": "空格（连续空格合并）"},
            {"value": "tab", "label": "制表符 Tab"},
            {"value": "comma", "label": "逗号 ,"},
            {"value": "pipe", "label": "竖线 |"},
        ],
        "help": "每行文本按此分隔符拆分成多列",
    },
    {
        "key": "output_delimiter",
        "label": "输出分隔符",
        "type": "select",
        "default": "space",
        "options": [
            {"value": "space", "label": "空格"},
            {"value": "tab", "label": "制表符 Tab"},
            {"value": "comma", "label": "逗号 ,"},
            {"value": "pipe", "label": "竖线 |"},
        ],
        "help": "转置后每一行用此分隔符连接各列",
    },
    {
        "key": "skip_empty_rows",
        "label": "跳过空行",
        "type": "bool",
        "default": True,
        "help": "分列后为空的行不参与转置",
    },
    {
        "key": "skip_empty_cells",
        "label": "过滤空单元格",
        "type": "bool",
        "default": False,
        "help": "拆分后产生的空字符串单元格会被移除（可能导致各行列数不一致）",
    },
]

# ── 分隔符映射 ──
_DELIMITER_MAP = {
    "space": None,    # 特殊处理：用 split() 合并连续空格
    "tab": "\t",
    "comma": ",",
    "pipe": "|",
}

_OUTPUT_DELIMITER_MAP = {
    "space": " ",
    "tab": "\t",
    "comma": ",",
    "pipe": "|",
}


def _split_line(line: str, delimiter: str, skip_empty_cells: bool) -> list:
    """按指定分隔符拆分一行文本，返回单元格列表"""
    if delimiter == "space":
        # 连续空格视为一个分隔符
        parts = line.split()
    else:
        sep = _DELIMITER_MAP.get(delimiter)
        if sep is None:
            parts = line.split()
        else:
            parts = line.split(sep)
            # 去除每个单元格首尾空白
            parts = [p.strip() for p in parts]

    if skip_empty_cells:
        parts = [p for p in parts if p != ""]

    return parts


def _transpose(matrix: list) -> list:
    """
    二维列表转置。
   各行长度可能不一致，缺失位置用空字符串 "" 补齐。
    """
    if not matrix:
        return []

    max_cols = max(len(row) for row in matrix) if matrix else 0
    if max_cols == 0:
        return []

    result = []
    for col in range(max_cols):
        new_row = []
        for row in matrix:
            if col < len(row):
                new_row.append(row[col])
            else:
                new_row.append("")  # 缺失补空
        result.append(new_row)

    return result


def process(texts: list, params: dict = None) -> list:
    """
    主处理函数。
    texts:  输入文本列表（已去重）
    params: 参数字典
    返回:   处理后的文本列表
    """
    params = params or {}
    delimiter = params.get("delimiter", "space")
    output_delimiter = params.get("output_delimiter", "space")
    skip_empty_rows = params.get("skip_empty_rows", True)
    skip_empty_cells = params.get("skip_empty_cells", False)

    if not texts:
        return texts

    out_sep = _OUTPUT_DELIMITER_MAP.get(output_delimiter, " ")

    # ── 第一步：每行分列，构建二维矩阵 ──
    matrix = []
    skipped_empty = 0
    for line in texts:
        line = line.strip()
        if not line:
            if skip_empty_rows:
                skipped_empty += 1
                continue
            else:
                matrix.append([])
                continue

        cells = _split_line(line, delimiter, skip_empty_cells)
        if not cells and skip_empty_rows:
            skipped_empty += 1
            continue
        matrix.append(cells)

    print(f"  [后处理] 空格分列：共 {len(texts)} 行，跳过空行 {skipped_empty} 行，有效 {len(matrix)} 行")

    if not matrix:
        return texts

    max_cols = max(len(row) for row in matrix)
    print(f"  [后处理] 最大列数: {max_cols}")

    # ── 第二步：行列转置 ──
    transposed = _transpose(matrix)
    print(f"  [后处理] 行列转置：{len(matrix)} 行 × {max_cols} 列 → {len(transposed)} 行 × {len(matrix)} 列")

    # ── 第三步：转置后每行重新拼接为文本 ──
    result = []
    for row in transposed:
        # 去掉尾部空单元格，避免多余分隔符
        while row and row[-1] == "":
            row.pop()
        if not row:
            continue
        result.append(out_sep.join(row))

    print(f"  [后处理] 转置完成，输出 {len(result)} 行")

    return result
