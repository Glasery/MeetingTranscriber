"""Ставит всё, чего нет в репозитории: библиотеки и ffmpeg. Запускается через setup.bat.

Модели скачиваются сами при первой расшифровке."""
import hashlib
import io
import subprocess
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = HERE / "venv" / "Scripts" / "python.exe"
FFMPEG = HERE / "tools" / "ffmpeg"
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
CHECK = "import torch, faster_whisper, pyannote.audio, customtkinter, tkinterdnd2, docx, scipy"


def works():
    return PYTHON.exists() and subprocess.run(
        [str(PYTHON), "-W", "ignore", "-c", CHECK], capture_output=True).returncode == 0


def install_libraries():
    if works():
        return
    print("Ставлю библиотеки. Скачается несколько гигабайт, это надолго...")
    subprocess.run([sys.executable, "-m", "venv", str(PYTHON.parents[1])], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check",
                    "-r", str(HERE / "requirements.txt")], check=True)
    if not works():
        sys.exit("Библиотеки установлены, но не загружаются. Запустите run_debug.bat.")


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "setup"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return r.read()


def install_ffmpeg(url=FFMPEG_URL):
    names = "ffmpeg.exe", "ffprobe.exe"
    if all((FFMPEG / "bin" / n).exists() for n in names):
        return
    print("Скачиваю ffmpeg (около 100 МБ)...")
    data, want = get(url), get(url + ".sha256").decode().split()[0].lower()
    if hashlib.sha256(data).hexdigest() != want:
        sys.exit("Архив ffmpeg скачался с ошибкой. Запустите setup.bat ещё раз.")
    (FFMPEG / "bin").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for item in z.namelist():
            name = item.rsplit("/", 1)[-1]
            if name in names:
                (FFMPEG / "bin" / name).write_bytes(z.read(item))
            elif name == "LICENSE":
                (FFMPEG / name).write_bytes(z.read(item))


def main():
    if sys.version_info < (3, 10) or struct.calcsize("P") != 8:
        sys.exit("Нужен 64-разрядный Python 3.10 или новее: https://www.python.org/downloads/")
    install_libraries()
    install_ffmpeg()
    print("Готово. Запуск: run.bat")
    if not (HERE / "hf_token.txt").exists():
        print("Чтобы разделять текст по собеседникам, нужен ключ Hugging Face: см. README.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"Не получилось: {e}")
