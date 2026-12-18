"""Сборка файла «для ИИ»: инструкция + глоссарий + транскрипт → txt / docx."""
from __future__ import annotations

import ctypes
import os
import re

import pipeline as P

DEFAULT_AI_COMMENT = (
    "Ниже - транскрипт деловой встречи. Текст получен автоматическим распознаванием речи: "
    "возможны ошибки в терминах, именах и названиях (сверяйся с глоссарием), "
    "реплики разделены по спикерам автоматически и изредка могут быть перепутаны.\n\n"
    "Я - Бизнес Аналитик.\n"
    "Мне нужно использовать транскрипт этого звонка для дальнейшей работы с проектом - "
    "создания ГЕП анализа, архитектурного плана и т.д. Преобразуй этот транскрипт в максимально "
    "полезный документ, который можно добавить в контекст проекта и использовать для дальнейшего "
    "анализа не проводя повторный анализ самого транскрипта. Язык используй тот же, что и на "
    "встрече (обычно - Украинский). Старайся избегать ИИ фраз и маркеров - длинных тире, "
    "точек с запятой, стрелочек и т.д.\n"
)

SECTION_TITLES = ("Инструкция", "Глоссарий", "Транскрипт")


def desktop_dir() -> str:
    """Рабочий стол (учитывает перенос в OneDrive); запасной вариант — %USERPROFILE%\\Desktop."""
    try:
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buf) == 0 and buf.value:
            return buf.value
    except (AttributeError, OSError):
        pass
    return os.path.join(os.path.expanduser("~"), "Desktop")


def clean_glossary(text: str) -> str:
    """Глоссарий без комментариев и пустых строк — в том виде, в каком его увидит ИИ."""
    lines = []
    for line in (text or "").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def default_speakers(transcript: str, label: str = "Спикер") -> list:
    """Спикеры, которым ещё не дали имя («Спикер 3»)."""
    pat = re.compile(rf"^{re.escape(label)} \d+$")
    return [n for n in P.speaker_names_in(transcript) if pat.match(n)]


def build_sections(instruction: str, glossary: str, transcript: str) -> list:
    """[(заголовок, текст)]; пустые инструкция/глоссарий пропускаются."""
    out = []
    if instruction.strip():
        out.append((SECTION_TITLES[0], instruction.strip()))
    g = clean_glossary(glossary)
    if g:
        out.append((SECTION_TITLES[1], g))
    out.append((SECTION_TITLES[2], transcript.strip()))
    return out


def to_txt(sections: list) -> str:
    return "\n\n".join(f"## {title}\n\n{body}" for title, body in sections).rstrip() + "\n"


def export_name(transcript_path: str) -> str:
    """«запись.transcript.txt» → «запись - для ИИ» (без расширения)."""
    base = os.path.basename(transcript_path or "транскрипт")
    for suffix in (".transcript.txt", ".txt"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
            break
    return f"{base} - для ИИ"


def write_txt(path: str, sections: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_txt(sections))


def write_docx(path: str, sections: list) -> None:
    from docx import Document

    doc = Document()
    for title, body in sections:
        doc.add_heading(title, level=1)
        speakers = set(P.speaker_names_in(body)) if title == SECTION_TITLES[2] else set()
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if not para:
                continue
            p = doc.add_paragraph()
            m = P._LABEL_RE.match(para) if speakers else None
            if m and m.group(2) in speakers:
                if m.group(1):
                    p.add_run(m.group(1))
                p.add_run(m.group(2) + ": ").bold = True
                p.add_run(para[m.end():])
            else:
                lines = para.split("\n")
                for i, line in enumerate(lines):
                    run = p.add_run(line)
                    if i < len(lines) - 1:
                        run.add_break()
    doc.save(path)


def write_export(path: str, sections: list) -> None:
    if path.lower().endswith(".docx"):
        write_docx(path, sections)
    else:
        write_txt(path, sections)
