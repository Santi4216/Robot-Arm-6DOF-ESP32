"""Repository hygiene: no personal data or secrets, English only, valid links, sane firmware pins."""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = {'.py', '.ino', '.md', '.yml', '.urdf', '.txt', '.json', '.h'}
SKIP_DIRS = {'.git', '__pycache__', '.venv'}


def text_files():
    for p in ROOT.rglob('*'):
        if p.is_file() and p.suffix in TEXT and not (SKIP_DIRS & set(p.parts)):
            yield p


class Hygiene(unittest.TestCase):
    def test_no_emails_or_secrets(self):
        email = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
        bad = re.compile(r'(password|passwd|ssid|api[_-]?key|token)\s*[:=]\s*["\'][^"\']+["\']', re.I)
        for p in text_files():
            if p.name == 'test_repo.py':
                continue
            s = p.read_text(encoding='utf-8')
            for m in email.findall(s):
                self.assertTrue(m.endswith('users.noreply.github.com'), f'{p}: {m}')
            self.assertIsNone(bad.search(s), p)

    def test_no_spanish_or_emoji(self):
        accents = re.compile('[\u00f1\u00e1\u00e9\u00ed\u00f3\u00fa\u00bf\u00a1\u00d1]')
        emoji = re.compile('[\U0001F300-\U0001FAFF\u2600-\u27BF]')
        for p in text_files():
            if p.name == 'LICENSE':
                continue
            for n, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
                if 'Su\u00e1rez' in line or 'Garc\u00eda' in line:   # the author's name
                    continue
                self.assertIsNone(accents.search(line), f'{p}:{n}: {line}')
                self.assertIsNone(emoji.search(line), f'{p}:{n}')

    def test_relative_markdown_links_exist(self):
        for p in ROOT.rglob('*.md'):
            if SKIP_DIRS & set(p.parts):
                continue
            for target in re.findall(r'\]\((?!https?:|#|mailto:)([^)\s]+)\)', p.read_text(encoding='utf-8')):
                self.assertTrue((p.parent / target.split('#')[0]).exists(), f'{p}: {target}')

    def test_firmware_pins_are_valid_and_unique(self):
        src = (ROOT / 'firmware' / 'robot_arm' / 'robot_arm.ino').read_text()
        servo = [int(x) for x in re.search(r'servoPins\[NUM_SERVOS\]\s*=\s*\{([^}]*)\}', src).group(1).split(',')]
        sensor = [int(x) for x in re.search(r'sensorPins\[NUM_ARM\]\s*=\s*\{([^}]*)\}', src).group(1).split(',')]
        self.assertEqual(len(set(servo + sensor)), len(servo + sensor))
        flash = set(range(6, 12))
        input_only = {34, 35, 36, 39}
        for pin in servo:
            self.assertNotIn(pin, flash)
            self.assertNotIn(pin, input_only)         # servos need output pins
            self.assertLessEqual(pin, 33)
        for pin in sensor:
            self.assertIn(pin, {32, 33, 34, 35, 36, 39})   # ADC1 only (ADC2 conflicts with Wi-Fi)

    def test_no_large_or_private_files(self):
        for p in ROOT.rglob('*'):
            if p.is_file() and not (SKIP_DIRS & set(p.parts)):
                self.assertLess(p.stat().st_size, 8_000_000, p)
                self.assertNotIn(p.suffix, {'.rar', '.zip', '.pdf', '.mp4'}, p)

    def test_git_history_uses_noreply_email(self):
        if not (ROOT / '.git').exists():
            self.skipTest('no .git directory')
        out = subprocess.run(['git', 'log', '--format=%ae%n%ce'], cwd=ROOT, capture_output=True, text=True).stdout
        for e in set(out.split()):
            self.assertTrue(e.endswith('users.noreply.github.com'), e)


if __name__ == '__main__':
    unittest.main()
