"""Консольный запуск: python transcribe.py ФАЙЛ [ФАЙЛ…] [--lang uk] [--speakers 3] …"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pipeline as P


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Транскрипция видео/аудио встреч с разметкой спикеров")
    ap.add_argument("files", nargs="+", help="видео- или аудиофайлы")
    ap.add_argument("--lang", choices=["auto", "uk", "ru", "en"], default="auto")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--speakers", type=int, help="точное число спикеров, если известно")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--no-diarize", action="store_true", help="без разметки спикеров")
    ap.add_argument("--timestamps", action="store_true", help="метки [мм:сс] у реплик")
    ap.add_argument("--multilingual", action="store_true", help="язык по сегментам (смешанная речь)")
    ap.add_argument("--no-cache", action="store_true", help="распознать заново, не беря результат из cache\\")
    ap.add_argument("--out", help="файл результата (только для одного входного файла)")
    args = ap.parse_args(argv)

    glossary = ""
    if os.path.exists(P.GLOSSARY_FILE):
        with open(P.GLOSSARY_FILE, encoding="utf-8-sig") as f:
            glossary = f.read()

    opts = P.Options(
        language=None if args.lang == "auto" else args.lang,
        model=args.model, glossary=glossary, diarize=not args.no_diarize,
        num_speakers=args.speakers, min_speakers=args.min_speakers,
        max_speakers=args.max_speakers, timestamps=args.timestamps,
        multilingual=args.multilingual,
    )

    last = {"stage": None, "t": 0.0}

    def progress(stage, frac, msg):
        now = time.time()
        if stage != last["stage"] or now - last["t"] > 2 or frac >= 1.0:
            print(f"  [{frac * 100:5.1f}%] {msg}", flush=True)
            last.update(stage=stage, t=now)

    rc = 0
    for src in args.files:
        if not os.path.isfile(src):
            print(f"Нет файла: {src}")
            rc = 1
            continue
        print(f"\n=== {src}")
        t = time.time()
        try:
            res = P.transcribe_file(src, opts, progress, use_cache=not args.no_cache)
        except Exception as e:  # noqa: BLE001 — показываем и идём к следующему файлу
            print(f"Ошибка: {e}")
            rc = 1
            continue
        dst = args.out if (args.out and len(args.files) == 1) else P.output_path(src)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(res.text)
        tm = ", ".join(f"{k} {v:.0f}с" for k, v in res.timings.items())
        print(f"Готово за {time.time() - t:.0f}с ({tm}). Язык: {res.language}, "
              f"спикеров: {res.speakers}\n→ {dst}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
