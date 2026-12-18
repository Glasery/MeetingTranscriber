"""Тесты чистой логики (без torch/моделей). Запуск: venv\\Scripts\\python.exe test_logic.py"""
import sys
import traceback

import pipeline as P

W, T = P.Word, P.Turn


def test_fmt_time():
    assert P.fmt_time(5) == "00:05"
    assert P.fmt_time(65.9) == "01:05"
    assert P.fmt_time(3725) == "1:02:05"
    assert P.fmt_time(-3) == "00:00"


def test_parse_glossary():
    txt = "# коммент\nOdoo, 1С; BAS\n\nOdoo\nРомашка # фирма\n"
    assert P.parse_glossary(txt) == ["Odoo", "1С", "BAS", "Ромашка"]
    assert P.parse_glossary("") == []


def test_assign_by_overlap():
    turns = [T(0, 5, "A"), T(5, 10, "B")]
    words = [W(1, 2, " раз"), W(4.8, 5.6, " два"), W(7, 8, " три")]
    got = [s for _, s in P.assign_speakers(words, turns)]
    assert got == ["A", "B", "B"], got


def test_assign_long_turn_started_early():
    turns = [T(0, 100, "A"), T(50, 51, "B")]  # перекрывающиеся ходы
    got = [s for _, s in P.assign_speakers([W(90, 91, " x")], turns)]
    assert got == ["A"], got


def test_assign_gap_nearest_and_inherit():
    turns = [T(0, 2, "A"), T(10, 12, "B")]
    words = [W(2.5, 2.8, " a"), W(9.2, 9.5, " b"), W(5, 6, " c")]
    got = [s for _, s in P.assign_speakers(words, turns)]
    # 2.5–2.8 рядом с A; 9.2–9.5 рядом с B; 5–6 далеко от всех → наследует B
    assert got == ["A", "B", "B"], got


def test_assign_no_turns():
    assert [s for _, s in P.assign_speakers([W(0, 1, " a")], [])] == [None]


def test_group_and_rename():
    lab = [(W(0, 1, " Привіт,"), "S5"), (W(1, 2, " як"), "S5"), (W(2, 3, " справи?"), "S5"),
           (W(3, 4, " Добре."), "S2"), (W(4, 5, " А"), "S5"), (W(5, 6, " ви?"), "S5")]
    utts = P.group_utterances(lab)
    assert [u.text for u in utts] == ["Привіт, як справи?", "Добре.", "А ви?"]
    assert P.rename_speakers(utts) == 2
    assert [u.speaker for u in utts] == ["Спикер 1", "Спикер 2", "Спикер 1"]
    assert (utts[0].start, utts[0].end) == (0, 3)


def test_group_splits_on_long_gap():
    lab = [(W(0, 1, " a"), None), (W(5, 6, " b"), None), (W(6.5, 7, " c"), None)]
    utts = P.group_utterances(lab, max_gap=2.0)
    assert [u.text for u in utts] == ["a", "b c"]
    assert P.rename_speakers(utts) == 0


def test_split_sentences():
    ws = [W(0, 1, " Так."), W(1, 2, " Добре"), W(2, 3, " ж?"), W(3, 4, " далі"), W(6, 7, " пауза")]
    assert [[w.text for w in s] for s in P.split_sentences(ws)] == \
        [[" Так."], [" Добре", " ж?"], [" далі"], [" пауза"]]


def _lab(spec):
    """'A:Є B:така B:специфіка' → [(Word, spk)], слова по 0.5 с."""
    out = []
    for i, item in enumerate(spec.split()):
        spk, txt = item.split(":")
        out.append((W(i * 0.5, i * 0.5 + 0.5, " " + txt), spk))
    return out


def test_smooth_absorbs_short_edge_run():
    got = P.smooth_sentence(_lab("A:Є B:така B:специфіка B:як B:компанія?"))
    assert [s for _, s in got] == ["B"] * 5


def test_smooth_absorbs_short_middle_run():
    got = P.smooth_sentence(_lab("A:раз A:два A:три B:чо A:чотири A:пять"))
    assert [s for _, s in got] == ["A"] * 6


def test_smooth_keeps_real_change():
    spec = "A:раз A:два A:три A:чотири B:пять B:шість B:сім B:вісім"
    got = P.smooth_sentence(_lab(spec))
    assert [s for _, s in got] == ["A"] * 4 + ["B"] * 4


def test_label_words_per_sentence():
    # Граница хода сдвинута: первое слово второй фразы попало к A.
    words = [W(0, 1, " Привіт."), W(1, 2, " Є"), W(2, 3, " така"), W(3, 4, " специфіка?")]
    turns = [T(0, 2, "A"), T(2, 4, "B")]
    got = [s for _, s in P.label_words(words, turns)]
    assert got == ["A", "B", "B", "B"], got


def test_hallucinations():
    assert P.is_hallucination(" Дякую за перегляд!")
    assert P.is_hallucination("Спасибо за просмотр.")
    assert P.is_hallucination("...")
    assert not P.is_hallucination("Дякую за перегляд презентації")


def test_drop_repeats():
    texts = ["так", "Так.", "так!", "так", "інше", "так"]
    assert P.drop_repeats(texts) == [0, 1, 4, 5]


def test_format_transcript():
    utts = [P.Utterance(0, 3, "Спикер 1", "Привіт."), P.Utterance(65, 66, "Спикер 2", "Добре.")]
    txt = P.format_transcript(utts, "Файл: x.mp4")
    assert txt == "Файл: x.mp4\n\nСпикер 1: Привіт.\n\nСпикер 2: Добре.\n"
    txt = P.format_transcript(utts, timestamps=True)
    assert txt.splitlines()[2] == "[01:05] Спикер 2: Добре."
    assert P.format_transcript([P.Utterance(0, 1, None, "текст")]) == "текст\n"


def test_speaker_names_and_rename():
    txt = ("Файл: x.mp4\nДлительность: 01:00 · Язык: uk\n\n"
           "Спикер 1: Привіт: як справи?\n\n[01:05] Спикер 2: Добре.\n\nСпикер 1: Ок.\n")
    assert P.speaker_names_in(txt) == ["Спикер 1", "Спикер 2"]
    out = P.rename_in_text(txt, {"Спикер 1": "Катерина", "Спикер 2": " Іван ", "Файл": "X"})
    assert "Катерина: Привіт: як справи?" in out
    assert "[01:05] Іван: Добре." in out
    assert "Катерина: Ок." in out
    assert out.startswith("Файл: x.mp4")
    assert P.rename_in_text(txt, {}) == txt


def test_export_sections_and_txt():
    import export as E
    tr = "Файл: x.mp4\nДлительность: 01:00\n\nКатерина: Привіт.\n\nСпикер 2: Добре.\n"
    assert E.default_speakers(tr) == ["Спикер 2"]
    assert E.default_speakers(P.rename_in_text(tr, {"Спикер 2": "Іван"})) == []
    secs = E.build_sections("  Сделай резюме. ", "# коммент\nOdoo, 1С\n\n", tr)
    assert [t for t, _ in secs] == ["Инструкция", "Глоссарий", "Транскрипт"]
    txt = E.to_txt(secs)
    assert txt.startswith("## Инструкция\n\nСделай резюме.\n\n## Глоссарий\n\nOdoo, 1С\n\n## Транскрипт\n\nФайл: x.mp4")
    assert [t for t, _ in E.build_sections("", "# только коммент", tr)] == ["Транскрипт"]


def test_export_name():
    import export as E
    assert E.export_name(r"C:\a\b c.transcript.txt") == "b c - для ИИ"
    assert E.export_name("заметки.TXT") == "заметки - для ИИ"
    assert E.export_name("") == "транскрипт - для ИИ"


def test_export_docx_roundtrip():
    import os, tempfile
    import export as E
    from docx import Document
    tr = "Файл: x.mp4\n\n[00:05] Катерина: Привіт: як справи?\n\nСпикер 2: Добре."
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "a.docx")
        E.write_export(path, E.build_sections("Інструкція\nрядок 2", "", tr))
        paras = Document(path).paragraphs
        texts = [p.text for p in paras]
        assert texts[0] == "Инструкция" and texts[1] == "Інструкція\nрядок 2", texts
        kat = next(p for p in paras if "Катерина" in p.text)
        assert kat.text == "[00:05] Катерина: Привіт: як справи?"
        assert [r.text for r in kat.runs if r.bold] == ["Катерина: "]
        assert not any(r.bold for p in paras if p.text.startswith("Файл") for r in p.runs)


def test_output_path():
    assert P.output_path(r"C:\a\b c.mp4") == r"C:\a\b c.transcript.txt"


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
