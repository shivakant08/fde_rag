from dataclasses import dataclass

@dataclass(frozen=True)
class MarkdownSection:
    section: str
    text: str

def chunk_markdown(markdown_text: str, max_chars:int = 450)-> list[MarkdownSection]:
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")

    lines = markdown_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "root"
    current_lines: list[str] = []
    in_fence = False

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence= not in_fence
            current_lines.append(line)
            continue

        if not in_fence and line.startswith("#"):
            if any(l.strip() for l in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = line.lstrip("#").strip() or "untitled"
            current_lines = []
        else:
            current_lines.append(line)


    if any(l.strip() for l in current_lines):
        sections.append((current_heading, current_lines))

    chunks: list[MarkdownSection] = []
    for heading, sec_lines in sections:
        block = "\n".join(sec_lines).strip()
        if not block:
            continue
        if len(block) <= max_chars:
            chunks.append(MarkdownSection(section=heading, text=block))
            continue

        paragraphs = [p.strip() for p in block.split("\n\n") if p.strip()]
        buf: list[str] = []
        buf_len = 0
        for para in paragraphs:
            sep = 2 if buf else 0
            if buf and buf_len + sep + len(para) > max_chars:
                chunks.append(MarkdownSection(section=heading, text="\n\n".join(buf)))
                buf = [para]
                buf_len = len(para)
            else:
                buf.append(para)
                buf_len += sep + len(para)

        if buf:
            chunks.append(MarkdownSection(section=heading, text="\n\n".join(buf)))

    return chunks 
    
        
