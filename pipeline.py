"""Ядро транскрибации: файл → аудио 16 кГц → диаризация (pyannote) → Whisper → текст по спикерам.

Чистая логика (сопоставление слов со спикерами, склейка реплик, фильтр галлюцинаций,
форматирование) не импортирует torch и покрыта тестами в test_logic.py.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg", "bin", "ffmpeg.exe")
FFPROBE = os.path.join(ROOT, "tools", "ffmpeg", "bin", "ffprobe.exe")
MODELS_DIR = os.path.join(ROOT, "models")
TOKEN_FILE = os.path.join(ROOT, "hf_token.txt")
GLOSSARY_FILE = os.path.join(ROOT, "glossary.txt")
CACHE_DIR = os.path.join(ROOT, "cache")
DIAR_MODEL = "pyannote/speaker-diarization-community-1"
SAMPLE_RATE = 16000

# progress(stage, fraction 0..1, message)
ProgressFn = Callable[[str, float, str], None]


class Cancelled(Exception):
    """Пользователь нажал «Стоп»."""


@dataclass
class Options:
    language: Optional[str] = None      # None = автоопределение; "uk" / "ru" / "en"
    model: str = "large-v3"
    glossary: str = ""                  # термины через запятую/перевод строки → hotwords
    diarize: bool = True
    num_speakers: Optional[int] = None  # точное число, если известно
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    timestamps: bool = False            # [мм:сс] в начале каждой реплики
    multilingual: bool = False          # определять язык по сегментам (смешанная речь)
    speaker_label: str = "Спикер"


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


@dataclass
class Utterance:
    start: float
    end: float
    speaker: Optional[str]
    text: str


@dataclass
class Result:
    text: str
    utterances: list = field(default_factory=list)
    language: str = ""
    duration: float = 0.0
    speakers: int = 0
    timings: dict = field(default_factory=dict)


# ---------------------------------------------------------------- чистая логика

def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_glossary(text: str) -> list:
    """Термины из текста: разделители — запятая, точка с запятой, перевод строки; '#' — комментарий."""
    terms = []
    for line in (text or "").splitlines():
        line = line.split("#", 1)[0]
        for part in re.split(r"[,;]", line):
            part = part.strip()
            if part and part not in terms:
                terms.append(part)
    return terms


def speaker_for(start: float, end: float, turns: list, starts: list,
                max_end: list) -> Optional[str]:
    """Спикер с наибольшим перекрытием интервала; если перекрытия нет — ближайший ход (≤ 1.5 с).

    turns отсортированы по началу; max_end[j] — максимум концов turns[0..j].
    """
    if not turns:
        return None
    i = bisect.bisect_right(starts, end)
    best, best_ov = None, 0.0
    # Ходы, начавшиеся до конца слова; длинный ход может начаться задолго до него.
    j = i - 1
    while j >= 0 and max_end[j] > start:
        t = turns[j]
        ov = min(end, t.end) - max(start, t.start)
        if ov > best_ov:
            best, best_ov = t.speaker, ov
        j -= 1
    if best is not None:
        return best
    mid = (start + end) / 2
    near, dist = None, 1.5
    for k in (i - 1, i):
        if 0 <= k < len(turns):
            t = turns[k]
            d = t.start - mid if mid < t.start else (mid - t.end if mid > t.end else 0.0)
            if d <= dist:
                near, dist = t.speaker, d
    return near


def assign_speakers(words: list, turns: list) -> list:
    """[(Word, speaker|None)]; слово без спикера наследует спикера предыдущего слова."""
    turns = sorted(turns, key=lambda t: t.start)
    starts = [t.start for t in turns]
    max_end, m = [], float("-inf")
    for t in turns:
        m = max(m, t.end)
        max_end.append(m)
    out, prev = [], None
    for w in words:
        spk = speaker_for(w.start, w.end, turns, starts, max_end) or prev
        out.append((w, spk))
        prev = spk
    return out


_SENT_END = re.compile(r"[.!?…]['\"»)]*$")


def split_sentences(words: list, max_gap: float = 1.0) -> list:
    """Слова → предложения: конец по .!?… или по паузе длиннее max_gap."""
    sents, cur = [], []
    for w in words:
        if cur and w.start - cur[-1].end > max_gap:
            sents.append(cur)
            cur = []
        cur.append(w)
        if _SENT_END.search(w.text.strip()):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents


def smooth_sentence(labeled: list, min_words: int = 3, min_dur: float = 1.0) -> list:
    """Внутри предложения поглощает короткие куски другого спикера соседними.

    Короткий кусок (< min_words слов или < min_dur с) — почти всегда сдвиг границы
    между таймкодами слов Whisper и ходами диаризации, а не реальная реплика.
    """
    runs = []  # [speaker, [(word, spk), …]]
    for w, spk in labeled:
        if runs and runs[-1][0] == spk:
            runs[-1][1].append((w, spk))
        else:
            runs.append([spk, [(w, spk)]])

    def weak(run):
        ws = run[1]
        return len(ws) < min_words or ws[-1][0].end - ws[0][0].start < min_dur

    while len(runs) > 1:
        idx = [i for i, r in enumerate(runs) if weak(r)]
        if not idx:
            break
        i = min(idx, key=lambda k: len(runs[k][1]))
        # Сливаем с более длинным соседом.
        left = runs[i - 1] if i > 0 else None
        right = runs[i + 1] if i + 1 < len(runs) else None
        target = left if (right is None or (left is not None and len(left[1]) >= len(right[1]))) else right
        if target is left:
            left[1].extend(runs[i][1])
        else:
            right[1][:0] = runs[i][1]
        del runs[i]
        # Соседи могли оказаться одного спикера — склеиваем.
        merged = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][1].extend(r[1])
            else:
                merged.append(r)
        runs = merged
    return [(w, r[0]) for r in runs for w, _ in r[1]]


def label_words(words: list, turns: list) -> list:
    """Спикер для каждого слова с выравниванием по предложениям."""
    labeled = assign_speakers(words, turns)
    out, pos = [], 0
    for sent in split_sentences(words):
        out.extend(smooth_sentence(labeled[pos:pos + len(sent)]))
        pos += len(sent)
    return out


def _join(parts: list) -> str:
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def group_utterances(labeled: list, max_gap: float = 30.0) -> list:
    """Склеивает подряд идущие слова одного спикера в реплики; длинная пауза тоже режет реплику."""
    utts, cur, parts = [], None, []
    for w, spk in labeled:
        if cur is not None and (spk != cur.speaker or w.start - cur.end > max_gap):
            cur.text = _join(parts)
            utts.append(cur)
            cur = None
        if cur is None:
            cur, parts = Utterance(w.start, w.end, spk, ""), []
        parts.append(w.text)
        cur.end = w.end
    if cur is not None:
        cur.text = _join(parts)
        utts.append(cur)
    return [u for u in utts if u.text]


def rename_speakers(utts: list, label: str = "Спикер") -> int:
    """SPEAKER_03 → «Спикер 1» по порядку первого появления. Возвращает число спикеров."""
    names = {}
    for u in utts:
        if u.speaker is None:
            continue
        if u.speaker not in names:
            names[u.speaker] = f"{label} {len(names) + 1}"
        u.speaker = names[u.speaker]
    return len(names)


# Типичные галлюцинации Whisper на тишине/музыке (сравнение без регистра и знаков).
HALLUCINATIONS = {
    "дякую за перегляд", "дякуємо за перегляд", "підписуйтесь на канал",
    "спасибо за просмотр", "продолжение следует", "субтитры сделал dimatorzok",
    "редактор субтитров асемкин корректор аегорова", "субтитры создавало сообщество amaraorg",
    "thank you for watching", "thanks for watching", "please subscribe",
}


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def is_hallucination(text: str) -> bool:
    n = _norm(text)
    return not n or n in HALLUCINATIONS


def drop_repeats(texts: list, max_run: int = 2) -> list:
    """Индексы сегментов, которые оставить: убирает зацикливание (> max_run одинаковых подряд)."""
    keep, prev, run = [], None, 0
    for i, t in enumerate(texts):
        n = _norm(t)
        run = run + 1 if n == prev else 1
        prev = n
        if run <= max_run:
            keep.append(i)
    return keep


def format_transcript(utts: list, header: str = "", timestamps: bool = False) -> str:
    lines = [header.rstrip(), ""] if header else []
    for u in utts:
        prefix = f"[{fmt_time(u.start)}] " if timestamps else ""
        who = f"{u.speaker}: " if u.speaker else ""
        lines.append(f"{prefix}{who}{u.text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_LABEL_RE = re.compile(r"^((?:\[[\d:]+\] )?)([^\n:\[]{1,40}): ", flags=re.M)


def _split_header(text: str):
    """(заголовок, тело): заголовок — блок «Файл: …» до первой пустой строки."""
    if text.startswith("Файл: ") and "\n\n" in text:
        head, body = text.split("\n\n", 1)
        return head + "\n\n", body
    return "", text


def speaker_names_in(text: str) -> list:
    """Метки спикеров в начале реплик (без заголовка), по порядку первого появления."""
    names = []
    for m in _LABEL_RE.finditer(_split_header(text)[1]):
        if m.group(2) not in names:
            names.append(m.group(2))
    return names


def rename_in_text(text: str, mapping: dict) -> str:
    """Заменяет метку спикера в начале реплик (учитывая [мм:сс]); пустые имена игнорируются."""
    mapping = {k: v.strip() for k, v in mapping.items() if v and v.strip() and v.strip() != k}
    if not mapping:
        return text
    head, body = _split_header(text)
    body = _LABEL_RE.sub(lambda m: m.group(1) + mapping.get(m.group(2), m.group(2)) + ": ", body)
    return head + body


def output_path(src: str) -> str:
    base, _ = os.path.splitext(src)
    return base + ".transcript.txt"


# ---------------------------------------------------------------- тяжёлая часть

def _check_stop(stop: Optional[threading.Event]):
    if stop is not None and stop.is_set():
        raise Cancelled()


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe_duration(src: str) -> float:
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", src],
                       capture_output=True, text=True, creationflags=_no_window())
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def extract_audio(src: str, dst: str, stop: Optional[threading.Event] = None):
    """Первая аудиодорожка → WAV 16 кГц моно."""
    proc = subprocess.Popen([FFMPEG, "-y", "-v", "error", "-i", src, "-map", "0:a:0",
                             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", dst],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=_no_window())
    while proc.poll() is None:
        if stop is not None and stop.is_set():
            proc.kill()
            proc.wait()
            raise Cancelled()
        time.sleep(0.2)
    if proc.returncode != 0:
        err = proc.stderr.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg не смог извлечь аудио: {err or proc.returncode}")


def load_wav(path: str):
    import numpy as np
    from scipy.io import wavfile
    sr, data = wavfile.read(path)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"Ожидалась частота {SAMPLE_RATE}, получена {sr}")
    return data.astype(np.float32) / 32768.0


def _prepare_cuda():
    """torch приносит CUDA 12 / cuDNN 9; ctranslate2 (faster-whisper) берёт DLL оттуда же."""
    import torch
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if hasattr(os, "add_dll_directory") and os.path.isdir(lib):
        os.add_dll_directory(lib)
    return torch


def read_token() -> str:
    try:
        with open(TOKEN_FILE, encoding="utf-8-sig") as f:
            return f.read().strip()
    except OSError:
        return ""


def run_diarization(audio, opts: Options, progress: ProgressFn,
                    stop: Optional[threading.Event]) -> list:
    torch = _prepare_cuda()
    from pyannote.audio import Pipeline

    progress("diarize", 0.0, "Загрузка модели диаризации…")
    token = read_token() or None
    pipe = Pipeline.from_pretrained(DIAR_MODEL, token=token, cache_dir=MODELS_DIR)
    if pipe is None:
        raise RuntimeError("Не удалось загрузить модель диаризации: проверьте hf_token.txt "
                           "и что условия модели приняты на huggingface.co")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe.to(device)

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        _check_stop(stop)
        if total and completed is not None:
            progress("diarize", min(1.0, completed / total), f"Диаризация: {step_name}")

    kwargs = {}
    if opts.num_speakers:
        kwargs["num_speakers"] = opts.num_speakers
    else:
        if opts.min_speakers:
            kwargs["min_speakers"] = opts.min_speakers
        if opts.max_speakers:
            kwargs["max_speakers"] = opts.max_speakers

    wave = torch.from_numpy(audio).unsqueeze(0)
    try:
        out = pipe({"waveform": wave, "sample_rate": SAMPLE_RATE}, hook=hook, **kwargs)
    finally:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ann = getattr(out, "exclusive_speaker_diarization", None) or getattr(out, "speaker_diarization", out)
    return [Turn(float(seg.start), float(seg.end), str(spk))
            for seg, _, spk in ann.itertracks(yield_label=True)]


def run_whisper(audio, duration: float, opts: Options, progress: ProgressFn,
                stop: Optional[threading.Event]):
    """→ (words, segments_kept, language)"""
    torch = _prepare_cuda()
    from faster_whisper import WhisperModel

    progress("asr", 0.0, f"Загрузка Whisper {opts.model}…")
    cuda = torch.cuda.is_available()
    model = WhisperModel(opts.model, device="cuda" if cuda else "cpu",
                         compute_type="float16" if cuda else "int8",
                         download_root=MODELS_DIR)
    terms = parse_glossary(opts.glossary)
    segs, info = model.transcribe(
        audio,
        language=opts.language or None,
        multilingual=opts.multilingual,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        word_timestamps=True,
        hotwords=", ".join(terms) or None,
    )
    raw = []
    try:
        for s in segs:
            _check_stop(stop)
            if is_hallucination(s.text):
                continue
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                continue
            raw.append(s)
            if duration:
                progress("asr", min(1.0, s.end / duration),
                         f"Распознавание: {fmt_time(s.end)} / {fmt_time(duration)}")
    finally:
        del model
        if cuda:
            torch.cuda.empty_cache()

    kept = [raw[i] for i in drop_repeats([s.text for s in raw])]
    words = []
    for s in kept:
        if s.words:
            words.extend(Word(w.start, w.end, w.word) for w in s.words)
        else:
            words.append(Word(s.start, s.end, " " + s.text.strip()))
    return words, kept, info.language


def cache_key(src: str, opts: Options, part: str) -> str:
    """Ключ кэша: файл (путь, размер, mtime) + параметры, влияющие на эту часть."""
    st = os.stat(src)
    if part == "asr":
        params = [opts.model, opts.language, opts.multilingual, parse_glossary(opts.glossary)]
    else:
        params = [opts.num_speakers, opts.min_speakers, opts.max_speakers]
    raw = json.dumps([os.path.abspath(src).lower(), st.st_size, int(st.st_mtime), part, params],
                     ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def cache_load(key: str):
    try:
        with open(os.path.join(CACHE_DIR, key + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cache_save(key: str, data) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, key + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def transcribe_file(src: str, opts: Options, progress: Optional[ProgressFn] = None,
                    stop: Optional[threading.Event] = None, use_cache: bool = True) -> Result:
    progress = progress or (lambda stage, frac, msg: None)
    timings = {}
    duration = probe_duration(src)

    asr_key = cache_key(src, opts, "asr")
    diar_key = cache_key(src, opts, "diarize")
    asr_c = cache_load(asr_key) if use_cache else None
    diar_c = cache_load(diar_key) if (use_cache and opts.diarize) else None
    need_audio = asr_c is None or (opts.diarize and diar_c is None)

    audio = None
    if need_audio:
        with tempfile.TemporaryDirectory(prefix="transcriber_") as tmp:
            wav = os.path.join(tmp, "audio.wav")
            t = time.time()
            progress("extract", 0.0, "Извлечение аудио…")
            extract_audio(src, wav, stop)
            audio = load_wav(wav)
            duration = duration or len(audio) / SAMPLE_RATE
            timings["extract"] = time.time() - t

    turns = []
    if opts.diarize:
        if diar_c is not None:
            turns = [Turn(*t) for t in diar_c["turns"]]
            progress("diarize", 1.0, "Диаризация: из кэша")
        else:
            _check_stop(stop)
            t = time.time()
            turns = run_diarization(audio, opts, progress, stop)
            timings["diarize"] = time.time() - t
            cache_save(diar_key, {"turns": [[t.start, t.end, t.speaker] for t in turns]})

    if asr_c is not None:
        words = [Word(*w) for w in asr_c["words"]]
        language = asr_c["language"]
        progress("asr", 1.0, "Распознавание: из кэша")
    else:
        _check_stop(stop)
        t = time.time()
        words, _, language = run_whisper(audio, duration, opts, progress, stop)
        timings["asr"] = time.time() - t
        cache_save(asr_key, {"language": language,
                             "words": [[w.start, w.end, w.text] for w in words]})

    if turns:
        utts = group_utterances(label_words(words, turns))
    else:
        # Без диаризации — абзацы по паузам.
        utts = group_utterances([(w, None) for w in words], max_gap=2.0)
    n_spk = rename_speakers(utts, opts.speaker_label)

    header = (f"Файл: {os.path.basename(src)}\n"
              f"Длительность: {fmt_time(duration)} · Язык: {language}"
              + (f" · Спикеров: {n_spk} (определены автоматически)" if n_spk else ""))
    text = format_transcript(utts, header, opts.timestamps)
    progress("done", 1.0, "Готово")
    return Result(text, utts, language, duration, n_spk, timings)
