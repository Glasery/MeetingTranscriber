"""Окно транскриптора (CustomTkinter).

Тяжёлая работа идёт в фоновом потоке; он пишет события в queue.Queue,
а UI-поток забирает их каждые 100 мс через self.after() — как в OllamaRP.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
from tkinterdnd2 import DND_FILES, TkinterDnD

import export as E
import pipeline as P

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SETTINGS_FILE = os.path.join(P.ROOT, "settings.json")
MEDIA_EXT = (".mp4 .mkv .mov .avi .webm .flv .ts .m4v .wmv "
             ".mp3 .wav .m4a .ogg .opus .flac .aac .wma").split()
MEDIA_TYPES = [("Видео и аудио", " ".join("*" + e for e in MEDIA_EXT)),
               ("Готовый транскрипт", "*.txt"), ("Все файлы", "*.*")]
LANGS = {"Авто": None, "Українська": "uk", "Русский": "ru", "English": "en"}
FORMATS = {"txt": ("Текст", "*.txt"), "docx": ("Word", "*.docx")}
# Доля этапа в общем прогрессе.
STAGE_SPAN = {"extract": (0.0, 0.02), "diarize": (0.02, 0.15), "asr": (0.15, 1.0), "done": (1.0, 1.0)}


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(data: dict) -> None:
    tmp = SETTINGS_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, SETTINGS_FILE)
    except OSError:
        pass


def parse_count(s: str):
    s = (s or "").strip()
    return int(s) if s.isdigit() and 0 < int(s) < 50 else None


def short_path(path: str, limit: int = 42) -> str:
    return path if len(path) <= limit else "…" + path[-(limit - 1):]


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        TkinterDnD._require(self)  # подключает tkdnd к этому Tcl-интерпретатору
        self.title("Транскриптор встреч")
        self.geometry("1280x840")
        self.minsize(1100, 680)

        self.settings = load_settings()
        self.save_dir = self.settings.get("save_dir") or E.desktop_dir()
        self.file = None               # исходная запись
        self.cur_path = None           # куда сохранён текущий транскрипт (None — ещё не сохранён)
        self.events: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.started = 0.0
        self.speaker_entries: dict = {}

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_left()
        self._build_right()
        self._load_glossary()
        self._build_speaker_fields()
        self._register_drop(self)
        self._bind_clipboard()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)
        if not os.path.exists(P.TOKEN_FILE):
            self._log("Нет hf_token.txt — разделение на спикеров не сможет скачать модель.")

    # ------------------------------------------------------------ разметка
    def _build_left(self):
        """Левая панель — то, что заполняется на каждом транскрипте."""
        left = ctk.CTkFrame(self, width=420)
        left.grid(row=0, column=0, sticky="nsw", padx=(10, 5), pady=10)
        left.grid_propagate(False)
        left.grid_columnconfigure(0, weight=1)
        bold = ctk.CTkFont(size=13, weight="bold")
        small = ctk.CTkFont(size=11)
        r = 0

        opt = ctk.CTkFrame(left, fg_color="transparent")
        opt.grid(row=r, column=0, sticky="ew", padx=10, pady=(10, 0))
        ctk.CTkLabel(opt, text="Спикеров").grid(row=0, column=0, sticky="w")
        # Без textvariable: иначе CTkEntry не показывает подсказку «авто».
        self.spk_entry = ctk.CTkEntry(opt, width=56, placeholder_text="авто")
        self.spk_entry.grid(row=0, column=1, sticky="w", padx=(6, 16))
        if self.settings.get("speakers"):
            self.spk_entry.insert(0, self.settings["speakers"])
        ctk.CTkLabel(opt, text="Язык").grid(row=0, column=2, sticky="w")
        self.lang_var = ctk.StringVar(value=self.settings.get("lang", "Авто"))
        self.lang_menu = ctk.CTkOptionMenu(opt, values=list(LANGS), variable=self.lang_var)
        self.lang_menu.grid(row=0, column=3, sticky="ew", padx=(6, 0))
        opt.grid_columnconfigure(3, weight=1)   # селектор языка — до правого края панели
        r += 1

        hdr = ctk.CTkFrame(left, fg_color="transparent")
        hdr.grid(row=r, column=0, sticky="ew", padx=10, pady=(12, 6))
        ctk.CTkLabel(hdr, text="Имена спикеров", font=bold).pack(side="left")
        self.apply_btn = ctk.CTkButton(hdr, text="Применить имена", width=130, height=26,
                                       command=self._apply_names)
        self.apply_btn.pack(side="right")
        # Ширина как у селектора языка — известна только после раскладки.
        self.after(50, self._match_apply_width)
        r += 1
        # Рассчитано на три спикера; больше — прокрутка.
        self.spk_frame = ctk.CTkScrollableFrame(left, height=150)
        self.spk_frame.grid(row=r, column=0, sticky="ew", padx=10)
        self.spk_frame.grid_columnconfigure(1, weight=1)
        r += 1

        hdr = ctk.CTkFrame(left, fg_color="transparent")
        hdr.grid(row=r, column=0, sticky="ew", padx=10, pady=(12, 6))
        ctk.CTkLabel(hdr, text="Комментарий для ИИ", font=bold).pack(side="left")
        ctk.CTkButton(hdr, text="Стандартный", width=100, height=26, fg_color="gray30",
                      command=self._reset_ai_comment).pack(side="right")
        r += 1
        self.ai_box = ctk.CTkTextbox(left, wrap="word", height=160)
        self.ai_box.grid(row=r, column=0, sticky="nsew", padx=10)
        self.ai_box.insert("1.0", self.settings.get("ai_comment", E.DEFAULT_AI_COMMENT))
        left.grid_rowconfigure(r, weight=3)
        r += 1

        ctk.CTkLabel(left, text="Глоссарий (термины, имена)", font=bold).grid(
            row=r, column=0, sticky="w", padx=10, pady=(12, 2))
        r += 1
        self.gloss_box = ctk.CTkTextbox(left, wrap="word", height=110)
        self.gloss_box.grid(row=r, column=0, sticky="nsew", padx=10)
        left.grid_rowconfigure(r, weight=1)
        r += 1
        ctk.CTkLabel(left, text="Подсказка для Whisper; попадает и в файл для ИИ",
                     text_color="gray", font=small).grid(row=r, column=0, sticky="w", padx=10, pady=(0, 8))

    def _match_apply_width(self):
        try:
            self.update_idletasks()
            px = self.lang_menu.winfo_width()
            if px > 1:
                scale = ctk.ScalingTracker.get_widget_scaling(self.apply_btn)
                self.apply_btn.configure(width=round(px / scale))
        except Exception:  # noqa: BLE001 — чисто косметика, не мешаем запуску
            pass

    def _build_right(self):
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        # Запись: зона перетаскивания + запуск.
        self.drop_zone = ctk.CTkFrame(right, height=64, border_width=2, border_color="gray35")
        self.drop_zone.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        self.drop_zone.grid_propagate(False)
        self.drop_zone.grid_columnconfigure(0, weight=1)
        self.drop_zone.grid_rowconfigure(0, weight=1)
        self.file_label = ctk.CTkLabel(self.drop_zone, text="Перетащите запись сюда или нажмите «Выбрать…»",
                                       text_color="gray", anchor="w", justify="left")
        self.file_label.grid(row=0, column=0, sticky="ew", padx=12)
        ctk.CTkButton(self.drop_zone, text="Выбрать…", width=100, fg_color="gray30",
                      command=self._pick_file).grid(row=0, column=1, padx=(6, 0))
        self.start_btn = ctk.CTkButton(self.drop_zone, text="▶  Транскрибировать", width=170, height=34,
                                       command=self._start)
        self.start_btn.grid(row=0, column=2, padx=(6, 0))
        self.stop_btn = ctk.CTkButton(self.drop_zone, text="■ Стоп", width=76, height=34, fg_color="#8a2b2b",
                                      hover_color="#a33", state="disabled", command=self._stop)
        self.stop_btn.grid(row=0, column=3, padx=(6, 10))

        self.status = ctk.CTkLabel(right, text="Готов к работе", anchor="w")
        self.status.grid(row=1, column=0, sticky="ew", padx=10)
        self.bar = ctk.CTkProgressBar(right)
        self.bar.set(0)
        self.bar.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))

        self.tabs = ctk.CTkTabview(right)
        self.tabs.grid(row=3, column=0, sticky="nsew", padx=10)
        t_text = self.tabs.add("Текст")
        t_set = self.tabs.add("Настройки")
        t_log = self.tabs.add("Журнал")

        t_text.grid_columnconfigure(0, weight=1)
        t_text.grid_rowconfigure(1, weight=1)
        self.result_label = ctk.CTkLabel(t_text, text="Транскрипта пока нет", anchor="w", text_color="gray")
        self.result_label.grid(row=0, column=0, sticky="ew")
        self.text_box = ctk.CTkTextbox(t_text, wrap="word", font=ctk.CTkFont(size=13))
        self.text_box.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

        self._build_settings_tab(t_set)

        t_log.grid_columnconfigure(0, weight=1)
        t_log.grid_rowconfigure(0, weight=1)
        self.log_box = ctk.CTkTextbox(t_log, wrap="word", font=ctk.CTkFont(family="Consolas", size=12))
        self.log_box.grid(row=0, column=0, sticky="nsew")

        bottom = ctk.CTkFrame(right, fg_color="transparent")
        bottom.grid(row=4, column=0, sticky="ew", padx=10, pady=10)
        ctk.CTkButton(bottom, text="Копировать всё", width=120, command=self._copy).pack(side="left")
        ctk.CTkButton(bottom, text="Сохранить", width=95, fg_color="gray30",
                      command=self._save).pack(side="left", padx=(6, 0))
        ctk.CTkButton(bottom, text="Сохранить как…", width=120, fg_color="gray30",
                      command=lambda: self._save(ask=True)).pack(side="left", padx=(6, 0))
        ctk.CTkButton(bottom, text="Открыть папку", width=110, fg_color="gray30",
                      command=self._open_folder).pack(side="left", padx=(6, 0))
        ctk.CTkButton(bottom, text="⬇  Скачать для ИИ", width=150, height=32, fg_color="#2b7a3d",
                      hover_color="#339148", command=self._export_ai).pack(side="right")
        self.fmt_var = ctk.StringVar(value=self.settings.get("ai_format", "txt"))
        ctk.CTkSegmentedButton(bottom, values=list(FORMATS), variable=self.fmt_var).pack(side="right", padx=6)

    def _build_settings_tab(self, tab):
        bold = ctk.CTkFont(size=13, weight="bold")
        small = ctk.CTkFont(size=11)
        tab.grid_columnconfigure(0, weight=1)
        r = 0

        ctk.CTkLabel(tab, text="Распознавание", font=bold).grid(row=r, column=0, sticky="w", pady=(6, 2))
        r += 1
        self.diar_var = ctk.BooleanVar(value=self.settings.get("diarize", True))
        self.ts_var = ctk.BooleanVar(value=self.settings.get("timestamps", False))
        self.ml_var = ctk.BooleanVar(value=self.settings.get("multilingual", False))
        for text, var, hint in (
                ("Разделять на собеседников", self.diar_var, "pyannote: «Спикер 1», «Спикер 2»…"),
                ("Метки времени [мм:сс]", self.ts_var, "в начале каждой реплики"),
                ("Смешанная речь (экспериментально)", self.ml_var,
                 "язык определяется для каждой фразы — для звонков, где мешают RU/UK/EN")):
            ctk.CTkCheckBox(tab, text=text, variable=var).grid(row=r, column=0, sticky="w", pady=(4, 0))
            r += 1
            ctk.CTkLabel(tab, text=hint, text_color="gray", font=small).grid(
                row=r, column=0, sticky="w", padx=(28, 0))
            r += 1

        ctk.CTkLabel(tab, text="Сохранение", font=bold).grid(row=r, column=0, sticky="w", pady=(16, 2))
        r += 1
        sv = ctk.CTkFrame(tab, fg_color="transparent")
        sv.grid(row=r, column=0, sticky="w")
        ctk.CTkLabel(sv, text="Папка:").pack(side="left")
        self.save_dir_label = ctk.CTkLabel(sv, text="", anchor="w")
        self.save_dir_label.pack(side="left", padx=6)
        ctk.CTkButton(sv, text="Изменить…", width=90, fg_color="gray30",
                      command=self._pick_save_dir).pack(side="left", padx=(6, 0))
        ctk.CTkButton(sv, text="Рабочий стол", width=100, fg_color="gray30",
                      command=lambda: self._set_save_dir(E.desktop_dir())).pack(side="left", padx=(6, 0))
        self._set_save_dir(self.save_dir)
        r += 1
        self.ask_var = ctk.BooleanVar(value=self.settings.get("ask_save", False))
        ctk.CTkCheckBox(tab, text="Спрашивать, куда сохранять", variable=self.ask_var).grid(
            row=r, column=0, sticky="w", pady=(8, 0))
        r += 1
        ctk.CTkLabel(tab, text="Иначе транскрипт и файл для ИИ сохраняются в папку выше без вопросов",
                     text_color="gray", font=small).grid(row=r, column=0, sticky="w", padx=(28, 0))

    # ------------------------------------------------------------ буфер обмена
    def _bind_clipboard(self):
        """Ctrl+C/V/X/A при русской/украинской раскладке (как в OllamaRP).

        Латиницу Tk обрабатывает сам; здесь ловим по физической клавише (Windows VK)
        и по кириллическим keysym. bind_all — действует во всех полях окна.
        """
        self.bind_all("<Control-KeyPress>", self._on_ctrl_key, add="+")
        self.bind_all("<Button-3>", self._show_context_menu, add="+")
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="Вырезать", command=lambda: self._ctx_do("<<Cut>>"))
        m.add_command(label="Копировать", command=lambda: self._ctx_do("<<Copy>>"))
        m.add_command(label="Вставить", command=lambda: self._ctx_do("<<Paste>>"))
        m.add_separator()
        m.add_command(label="Выделить всё", command=lambda: self._ctx_do("select_all"))
        self._ctx_menu = m
        self._ctx_target = None

    def _on_ctrl_key(self, event):
        ks = event.keysym.lower()
        if ks in ("c", "v", "x", "a"):
            return                       # латиница — у Tk уже есть биндинги
        kc = event.keycode               # Windows VK: C=67 V=86 X=88 A=65
        if ks == "cyrillic_es" or kc == 67:
            what = "<<Copy>>"
        elif ks == "cyrillic_em" or kc == 86:
            what = "<<Paste>>"
        elif ks == "cyrillic_che" or kc == 88:
            what = "<<Cut>>"
        elif ks == "cyrillic_ef" or kc == 65:
            what = "select_all"
        else:
            return
        try:
            self._do_edit(event.widget, what)
            return "break"
        except (tk.TclError, AttributeError):
            return

    @staticmethod
    def _do_edit(w, what):
        if what != "select_all":
            w.event_generate(what)
            return
        cls = w.winfo_class()
        if cls == "Text":
            w.tag_remove("sel", "1.0", "end")
            w.tag_add("sel", "1.0", "end-1c")
            w.mark_set("insert", "end-1c")
        elif cls in ("Entry", "TEntry"):
            w.selection_range(0, "end")  # без icursor — он сбрасывает выделение
        else:
            w.event_generate("<<SelectAll>>")

    def _show_context_menu(self, event):
        w = event.widget
        if not isinstance(w, tk.Misc) or w.winfo_class() not in ("Entry", "TEntry", "Text"):
            return
        self._ctx_target = w
        state = "disabled" if str(w.cget("state")) == "disabled" else "normal"
        for label in ("Вырезать", "Вставить"):
            self._ctx_menu.entryconfigure(label, state=state)
        try:
            w.focus_set()
            self._ctx_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._ctx_menu.grab_release()

    def _ctx_do(self, what):
        if self._ctx_target is not None:
            try:
                self._do_edit(self._ctx_target, what)
            except (tk.TclError, AttributeError):
                pass

    # ------------------------------------------------------------ drag & drop
    def _register_drop(self, widget):
        try:
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._on_drop)
        except Exception:  # noqa: BLE001 — некоторые служебные виджеты не принимают регистрацию
            pass
        for child in widget.winfo_children():
            self._register_drop(child)

    def _on_drop(self, event):
        paths = [p for p in self.tk.splitlist(event.data) if p]
        if paths:
            if len(paths) > 1:
                self._log(f"Перетащено {len(paths)} файлов — беру первый.")
            self._set_file(paths[0])
        return event.action

    # ------------------------------------------------------------ файл
    def _pick_file(self):
        path = filedialog.askopenfilename(title="Выберите запись", filetypes=MEDIA_TYPES,
                                          initialdir=self.settings.get("last_dir") or None)
        if path:
            self._set_file(path)

    def _set_file(self, path: str):
        if self.worker is not None:
            self._log("Идёт обработка — новый файл можно выбрать после её окончания.")
            return
        path = os.path.normpath(path)
        if not os.path.isfile(path):
            messagebox.showwarning("Файл", f"Это не файл:\n{path}")
            return
        self.settings["last_dir"] = os.path.dirname(path)
        if path.lower().endswith(".txt"):
            self._load_transcript(path)
            return
        if os.path.splitext(path)[1].lower() not in MEDIA_EXT and not messagebox.askyesno(
                "Файл", "Расширение не похоже на видео/аудио. Всё равно использовать?"):
            return
        self.file = path
        dur = P.probe_duration(path)
        size = os.path.getsize(path) / 1024 ** 3
        info = f"{P.fmt_time(dur)} · {size:.2f} ГБ" if dur else f"{size:.2f} ГБ"
        self.file_label.configure(text=f"{os.path.basename(path)}    ·    {info}",
                                  text_color=("gray10", "gray90"))
        self.drop_zone.configure(border_color="#2b7a3d")
        self.status.configure(text="Файл выбран — нажмите «Транскрибировать»")

    def _load_transcript(self, path: str):
        """Открыть готовый .txt — чтобы переименовать спикеров или выгрузить для ИИ."""
        try:
            with open(path, encoding="utf-8-sig") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            messagebox.showerror("Файл", f"Не удалось прочитать:\n{e}")
            return
        self._show_text(text, path)
        self._log(f"Открыт транскрипт: {path}")

    # ------------------------------------------------------------ настройки
    def _set_save_dir(self, path: str):
        self.save_dir = path
        self.save_dir_label.configure(text=short_path(path, 60))

    def _pick_save_dir(self):
        path = filedialog.askdirectory(title="Папка для сохранения", initialdir=self.save_dir)
        if path:
            self._set_save_dir(os.path.normpath(path))

    def _load_glossary(self):
        try:
            with open(P.GLOSSARY_FILE, encoding="utf-8-sig") as f:
                self.gloss_box.insert("1.0", f.read())
        except OSError:
            pass

    def _glossary_text(self) -> str:
        return self.gloss_box.get("1.0", "end").rstrip() + "\n"

    def _persist(self):
        self.settings.update(
            lang=self.lang_var.get(), speakers=self.spk_entry.get().strip(),
            diarize=self.diar_var.get(), timestamps=self.ts_var.get(),
            multilingual=self.ml_var.get(), save_dir=self.save_dir, ask_save=self.ask_var.get(),
            ai_format=self.fmt_var.get(), ai_comment=self.ai_box.get("1.0", "end-1c"))
        save_settings(self.settings)
        try:
            with open(P.GLOSSARY_FILE, "w", encoding="utf-8") as f:
                f.write(self._glossary_text())
        except OSError as e:
            self._log(f"Не удалось сохранить глоссарий: {e}")

    def _reset_ai_comment(self):
        self.ai_box.delete("1.0", "end")
        self.ai_box.insert("1.0", E.DEFAULT_AI_COMMENT)

    # ------------------------------------------------------------ запуск
    def _start(self):
        if self.worker is not None:
            return
        if not self.file:
            self._pick_file()
            if not self.file:
                return
        self._persist()
        opts = P.Options(language=LANGS.get(self.lang_var.get()), glossary=self._glossary_text(),
                         diarize=self.diar_var.get(), num_speakers=parse_count(self.spk_entry.get()),
                         timestamps=self.ts_var.get(), multilingual=self.ml_var.get())
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.bar.set(0)
        self.started = time.time()
        self._log(f"Старт: {self.file}")
        self.worker = threading.Thread(target=self._work, args=(self.file, opts), daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_event.set()
        self.status.configure(text="Останавливаю…")

    def _work(self, src, opts):
        """Фоновый поток: только кладёт события в очередь, UI не трогает."""
        def progress(stage, frac, msg):
            a, b = STAGE_SPAN.get(stage, (0.0, 1.0))
            self.events.put(("progress", a + (b - a) * frac, msg))

        try:
            res = P.transcribe_file(src, opts, progress, self.stop_event)
            self.events.put(("done", src, res))
        except P.Cancelled:
            self.events.put(("log", "Остановлено пользователем."))
        except Exception as e:  # noqa: BLE001
            self.events.put(("error", f"{e}\n{traceback.format_exc()}"))
        self.events.put(("finished",))

    def _poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "progress":
                    self.bar.set(max(0.0, min(1.0, ev[1])))
                    self.status.configure(text=ev[2])
                elif kind == "done":
                    _, src, res = ev
                    tm = ", ".join(f"{k} {v:.0f}с" for k, v in res.timings.items()) or "из кэша"
                    self._log(f"Готово за {time.time() - self.started:.0f}с ({tm}); "
                              f"язык {res.language}, спикеров {res.speakers}")
                    self._show_text(res.text, None)
                    self._save(default_name=os.path.basename(P.output_path(src)))
                elif kind == "error":
                    self._log(f"ОШИБКА: {ev[1]}")
                    self.tabs.set("Журнал")
                    self.status.configure(text="Ошибка — подробности во вкладке «Журнал»")
                elif kind == "log":
                    self._log(ev[1])
                elif kind == "finished":
                    self.worker = None
                    self.start_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    if self.stop_event.is_set():
                        self.status.configure(text="Остановлено")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------ транскрипт
    def _log(self, msg: str):
        self.log_box.insert("end", time.strftime("%H:%M:%S ") + msg + "\n")
        self.log_box.see("end")

    def _text(self) -> str:
        return self.text_box.get("1.0", "end-1c")

    def _show_text(self, text: str, path):
        self.cur_path = path
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", text)
        self._update_result_label()
        self._build_speaker_fields()
        self.tabs.set("Текст")

    def _update_result_label(self):
        if self.cur_path:
            self.result_label.configure(text=f"Файл: {self.cur_path}", text_color=("gray10", "gray90"))
        else:
            self.result_label.configure(text="Не сохранён — нажмите «Сохранить»", text_color="#d08a2b")

    def _build_speaker_fields(self):
        for w in self.spk_frame.winfo_children():
            w.destroy()
        self.speaker_entries = {}
        text = self._text()
        names = P.speaker_names_in(text)
        if not names:
            ctk.CTkLabel(self.spk_frame, text="Появятся после транскрипции", text_color="gray").grid(
                row=0, column=0, columnspan=2, sticky="w", pady=4)
            return
        small = ctk.CTkFont(size=11)
        for i, name in enumerate(names):
            ctk.CTkLabel(self.spk_frame, text=name, width=80, anchor="w").grid(
                row=2 * i, column=0, sticky="w", pady=(6, 0))
            e = ctk.CTkEntry(self.spk_frame, placeholder_text="имя")
            e.grid(row=2 * i, column=1, sticky="ew", padx=(4, 2), pady=(6, 0))
            self.speaker_entries[name] = e
            # Образец — первая заметная реплика, чтобы понять, кто это.
            sample = next((ln.split(": ", 1)[1] for ln in text.splitlines()
                           if ": " in ln and ln.split(": ", 1)[0].split("] ")[-1] == name
                           and len(ln) > len(name) + 25), "")
            ctk.CTkLabel(self.spk_frame, text=sample[:60] + ("…" if len(sample) > 60 else ""),
                         text_color="gray", font=small, anchor="w").grid(
                row=2 * i + 1, column=0, columnspan=2, sticky="w")

    def _target_path(self, default_name: str, ext: str, ask: bool, title: str, types=None):
        """Путь сохранения: диалог или папка по умолчанию. None — пользователь отменил."""
        if ask:
            types = types or [FORMATS[ext]]
            path = filedialog.asksaveasfilename(
                parent=self, title=title, initialdir=self.save_dir, initialfile=default_name,
                defaultextension="." + ext, filetypes=types)
            if path:
                self._set_save_dir(os.path.dirname(os.path.normpath(path)))
            return os.path.normpath(path) if path else None
        os.makedirs(self.save_dir, exist_ok=True)
        return os.path.join(self.save_dir, default_name)

    def _save(self, ask: bool = False, default_name: str = None):
        text = self._text()
        if not text.strip():
            return
        if self.cur_path and not ask and default_name is None:
            path = self.cur_path                       # пересохранить на то же место
        else:
            name = default_name or (os.path.basename(self.cur_path) if self.cur_path else
                                    os.path.basename(P.output_path(self.file or "транскрипт.txt")))
            path = self._target_path(name, "txt", ask or self.ask_var.get(), "Сохранить транскрипт")
            if not path:
                self._log("Транскрипт не сохранён (отмена) — он остаётся в окне.")
                self._update_result_label()
                return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError as e:
            messagebox.showerror("Сохранение", f"Не удалось сохранить:\n{e}")
            return
        self.cur_path = path
        self._update_result_label()
        self._log(f"Сохранено → {path}")
        self.status.configure(text=f"Сохранено: {os.path.basename(path)}")

    def _apply_names(self) -> bool:
        mapping = {k: e.get() for k, e in self.speaker_entries.items() if e.get().strip()}
        if not mapping:
            return False
        text = P.rename_in_text(self._text(), mapping)
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", text)
        self._build_speaker_fields()
        self._log("Имена применены: " + ", ".join(f"{k} → {v.strip()}" for k, v in mapping.items()))
        if self.cur_path:
            self._save()
        return True

    # ------------------------------------------------------------ выгрузка для ИИ
    def _export_ai(self):
        text = self._text()
        if not text.strip():
            messagebox.showinfo("Для ИИ", "Сначала получите или откройте транскрипт.")
            return

        typed = {k: e.get().strip() for k, e in self.speaker_entries.items() if e.get().strip()}
        if typed:
            if messagebox.askyesno("Имена спикеров",
                                   "В «Именах спикеров» есть введённые, но не применённые "
                                   "имена.\n\nПрименить их перед выгрузкой?"):
                self._apply_names()
                text = self._text()

        unnamed = E.default_speakers(text)
        if unnamed:
            ans = messagebox.askyesnocancel(
                "Имена не заданы",
                f"У спикеров нет имён: {', '.join(unnamed)}.\n"
                "ИИ разберётся лучше, если указать, кто есть кто.\n\n"
                "Да — заполнить имена сейчас\nНет — выгрузить как есть\nОтмена — ничего не делать",
                icon="warning")
            if ans is None:
                return
            if ans:
                # Поля имён на левой панели: подсвечиваем незаполненные, курсор — в первое.
                for name in unnamed:
                    e = self.speaker_entries.get(name)
                    if e is not None:
                        e.configure(border_color="#d08a2b")
                first = self.speaker_entries.get(unnamed[0])
                if first is not None:
                    first.focus_set()
                self.status.configure(text="Впишите имена и нажмите «Применить имена», затем снова «Скачать для ИИ»")
                return

        self._persist()
        ext = self.fmt_var.get()
        name = E.export_name(self.cur_path or P.output_path(self.file or "транскрипт.txt")) + "." + ext
        # В диалоге выбранный формат первым, второй — на случай, если передумали.
        types = [FORMATS[ext]] + [v for k, v in FORMATS.items() if k != ext]
        path = self._target_path(name, ext, self.ask_var.get(), "Сохранить файл для ИИ", types)
        if not path:
            return
        sections = E.build_sections(self.ai_box.get("1.0", "end-1c"), self._glossary_text(), text)
        try:
            E.write_export(path, sections)
        except ImportError:
            messagebox.showerror("Для ИИ", "Для docx нужен пакет python-docx.")
            return
        except OSError as e:
            messagebox.showerror("Для ИИ", f"Не удалось сохранить:\n{e}")
            return
        self._log(f"Файл для ИИ → {path}")
        self.status.configure(text=f"Файл для ИИ сохранён: {os.path.basename(path)}")
        if messagebox.askyesno("Для ИИ", f"Сохранено:\n{path}\n\nПоказать в папке?"):
            subprocess.Popen(["explorer", "/select,", path])

    # ------------------------------------------------------------ прочее
    def _copy(self):
        self.clipboard_clear()
        self.clipboard_append(self._text())
        self.status.configure(text="Текст скопирован в буфер обмена")

    def _open_folder(self):
        if self.cur_path and os.path.exists(self.cur_path):
            subprocess.Popen(["explorer", "/select,", self.cur_path])
        else:
            os.startfile(self.save_dir)

    def _on_close(self):
        if self.worker is not None and not messagebox.askyesno(
                "Идёт обработка", "Обработка ещё идёт. Прервать и закрыть?"):
            return
        self.stop_event.set()
        try:
            self._persist()
        except Exception:  # noqa: BLE001 — закрытие не должно падать
            pass
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
