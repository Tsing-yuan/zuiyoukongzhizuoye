"""从既有 JSON 读取正文数值，生成 LaTeX 命令和可核对的来源表。"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re


TEX = Path(__file__).resolve().parents[1]
DATA = TEX.parent / "data"
SOURCES = {path.stem: path for path in DATA.glob("*.json")}
VALUES = re.compile(r"\\numval\{([^{}]+)\}\{([^{}]+)\}")
DERIVED = {}


def read(path):
    """读取 JSON 指针指向的值，支持列表元素和标准转义。"""
    source, *keys = path.split("/")
    if source == "derived":
        formula, operands = DERIVED[keys[0]]
        return formula(*(read(operand) for operand in operands))
    value = json.loads(SOURCES[source].read_text(encoding="utf-8"))
    for key in keys:
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def display(value, spec):
    """按给定精度输出，乘数用于单位转换。"""
    precision, _, factor = spec.partition("*")
    if factor:
        value = float(value) * float(factor)
    if isinstance(value, (int, float)) and value == 0 and "e" in precision:
        return "0"
    rendered = format(value, precision)
    if "e" in rendered:
        mantissa, exponent = rendered.split("e")
        return rf"{mantissa}\times 10^{{{int(exponent)}}}"
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="更新 numbers.tex")
    parser.add_argument("--dir", metavar="DIR",
                        help="可选：扫描项目根下 DIR 目录（含子目录）中的全部 .tex，"
                             "写入 DIR/numbers.tex，如 --dir paper；缺省时扫描 report/tex，行为不变")
    args = parser.parse_args()
    header = "% 由 tools/numbers.py 生成，输入来自 code/data。"
    if args.dir:
        target = TEX.parent / args.dir
        if not target.is_dir():
            parser.error(f"找不到目录 {args.dir}（相对仓库根）")
        inputs = sorted(path for path in target.rglob("*.tex") if path.name != "numbers.tex")
        header = f"% 由 report/tex/tools/numbers.py --dir {args.dir} 生成，输入来自 code/data。"
    else:
        target = TEX
        inputs = sorted(path for path in TEX.glob("*.tex") if path.name != "numbers.tex")
    uses = defaultdict(set)
    for path in inputs:
        if path.exists():
            for pointer, spec in VALUES.findall(path.read_text(encoding="utf-8")):
                uses[pointer, spec].add(path.stem)
    commands = [header]
    for pointer, spec in uses:
        value = display(read(pointer), spec)
        commands.append(rf"\expandafter\def\csname value:\detokenize{{{pointer}:{spec}}}\endcsname{{{value}}}")
    if args.write:
        (target / "numbers.tex").write_bytes(("\n".join(commands) + "\n").encode("utf-8"))  # 各平台都写 LF
    else:
        print("| 位置 | 显示值 | JSON 文件及键 |")
        print("| --- | --- | --- |")
        for (pointer, spec), locations in uses.items():
            file, key = pointer.split("/", 1)
            value = display(read(pointer), spec)
            if file == "derived":
                _, operands = DERIVED[key]
                addresses = [operand.split("/", 1) for operand in operands]
                origin = "、".join(f"`{SOURCES[name].name}` · `{pointer}`" for name, pointer in addresses)
            else:
                origin = f"`{SOURCES[file].name}` · `{key}`"
            print(f"| {', '.join(sorted(locations))} | `{value}` | {origin} |")


if __name__ == "__main__":
    main()
