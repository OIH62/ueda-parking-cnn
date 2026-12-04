"""기존 실행 명령과 import를 지원한다. 서버 구현은 web/live_server.py에 있다."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.web import live_server

if __name__ == "__main__":
    live_server.main()
else:
    sys.modules[__name__] = live_server
