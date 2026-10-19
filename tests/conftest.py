import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory) -> Path:
    """10 s, 25 fps synthetic clip with a keyframe every 2 s (GOP 50)."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("vid") / "test.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=25",
         "-c:v", "libx264", "-g", "50", "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )
    return out
