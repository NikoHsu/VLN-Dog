import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.voice.tts import TtsService


class TtsServiceTest(unittest.TestCase):
    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            TtsService(["true"], max_pending=0)
        with self.assertRaises(ValueError):
            TtsService(["true"], echo_cooldown_s=-1.0)

    def test_echo_is_ignored_while_reply_is_pending(self):
        service = TtsService(["true"], echo_cooldown_s=0.0)
        service._outstanding.add(1)
        with patch.object(service, "is_alive", return_value=True):
            self.assertTrue(service.should_ignore_transcript("去护士站"))

    def test_echo_cooldown_expires(self):
        service = TtsService(["true"], echo_cooldown_s=0.5)
        service._last_finished_at = 10.0
        with patch("vlm_dog.voice.tts.time.monotonic", return_value=10.4):
            self.assertTrue(service.should_ignore_transcript("去护士站"))
        with patch("vlm_dog.voice.tts.time.monotonic", return_value=10.6):
            self.assertFalse(service.should_ignore_transcript("去护士站"))

    def test_delayed_transcript_matching_recent_reply_is_ignored(self):
        service = TtsService(
            ["true"],
            echo_cooldown_s=0.0,
            echo_memory_s=15.0,
            echo_similarity=0.72,
        )
        service._recent_replies.append(("好的正在前往护士站", 10.0))
        with patch("vlm_dog.voice.tts.time.monotonic", return_value=14.0):
            self.assertTrue(
                service.should_ignore_transcript("好的，正在前往护士站。")
            )
            self.assertTrue(service.should_ignore_transcript("正在前往护士站"))

    def test_short_user_command_is_not_treated_as_echo(self):
        service = TtsService(
            ["true"],
            echo_cooldown_s=0.0,
            echo_memory_s=15.0,
            echo_similarity=0.72,
            echo_min_chars=6,
        )
        service._recent_replies.append(("好的正在前往护士站", 10.0))
        with patch("vlm_dog.voice.tts.time.monotonic", return_value=14.0):
            self.assertFalse(service.should_ignore_transcript("去护士站"))

    def test_wait_until_idle_returns_immediately_when_empty(self):
        service = TtsService(["true"])
        self.assertTrue(service.wait_until_idle(timeout_s=0.1))

    def test_wait_until_idle_times_out_while_reply_pending(self):
        service = TtsService(["true"])
        service._outstanding.add(1)
        self.assertFalse(service.wait_until_idle(timeout_s=0.05))


if __name__ == "__main__":
    unittest.main()
