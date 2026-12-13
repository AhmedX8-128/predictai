import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8101"


def start():
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "127.0.0.1", "--port", "8101"],
        cwd=ROOT,
    )
    try:
        for _ in range(60):
            if api.poll() is not None:
                raise SystemExit("API stopped. Check dependencies and port 8101.")
            try:
                with urlopen(f"{API}/openapi.json", timeout=1) as response:
                    if b'PredictAI' in response.read():
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(0.5)
        else:
            raise SystemExit("API did not start on port 8101.")

        print("Dashboard: http://127.0.0.1:8501", flush=True)
        dashboard = subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
             "--server.address=127.0.0.1", "--server.port=8501",
             "--browser.gatherUsageStats=false"],
            cwd=ROOT,
            env={**os.environ, "PREDICTAI_API_URL": API},
        )
        return dashboard.returncode
    finally:
        if api.poll() is None:
            api.terminate()
            api.wait()


if __name__ == "__main__":
    try:
        sys.exit(start())
    except KeyboardInterrupt:
        print("PredictAI stopped.")
