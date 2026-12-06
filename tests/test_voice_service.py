import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.voice import VoiceCommandService, parse_voice_line


class VoiceLineTest(unittest.TestCase):
    def test_transcript_event_is_parsed(self):
        transcript = parse_voice_line(
            json.dumps(
                {
                    "event": "transcript",
                    "text": "去护士站",
                    "source": "microphone",
                    "elapsed_s": 1.2,
                },
                ensure_ascii=False,
            )
        )
        self.assertEqual(transcript.text, "去护士站")
        self.assertEqual(transcript.elapsed_s, 1.2)

    def test_non_transcript_or_invalid_json_is_ignored(self):
        self.assertIsNone(parse_voice_line('{"event":"ready"}'))
        self.assertIsNone(parse_voice_line("not json"))


class VoiceCommandServiceTest(unittest.TestCase):
    def test_reads_transcript_from_worker_process(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            worker = Path(temp_dir) / "worker.py"
            worker.write_text(
                textwrap.dedent(
                    """
                    import json
                    print(json.dumps({"event": "ready", "model": "fake", "source": "test"}), flush=True)
                    print(json.dumps({"event": "transcript", "text": "去楼梯", "source": "test"}, ensure_ascii=False), flush=True)
                    """
                ),
                encoding="utf-8",
            )
            service = VoiceCommandService([sys.executable, str(worker)], log=lambda _: None)
            service.start()
            self.assertTrue(service.ready.wait(timeout=5.0))
            deadline = time.monotonic() + 5.0
            transcripts = []
            while time.monotonic() < deadline and not transcripts:
                transcripts.extend(service.poll())
                time.sleep(0.02)
            service.close()
            self.assertEqual([item.text for item in transcripts], ["去楼梯"])


if __name__ == "__main__":
    unittest.main()
