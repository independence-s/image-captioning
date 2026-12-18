"""Local, in-memory image caption demo. Run with python -m scripts.caption_web."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
import traceback

from PIL import Image, ImageOps

from scripts.caption_image import load_captioner

PAGE = Path(__file__).with_name('caption_web.html')
DEFAULT_MODEL = Path('outputs/siglip_grid14_followup/lastblock_prep/frozen/best.pt')
MAX_BYTES = 15 * 1024 * 1024
PREDICTIONS = Path('outputs/siglip_grid14_followup/demo_posthoc_test_beam3/predictions.json')
IMAGES = Path('data/flickr30k/flickr30k-images')


def load_test_rows():
    """Keep upload inference usable even without local evaluation files."""
    try:
        rows = json.loads(PREDICTIONS.read_text(encoding='utf-8'))
        if not isinstance(rows, list) or not rows or not all(
            isinstance(row, dict) and isinstance(row.get('filename'), str)
            and Path(row['filename']).name == row['filename'] and row['filename'].lower().endswith('.jpg')
            and isinstance(row.get('generated'), str) and isinstance(row.get('references'), list)
            and len(row['references']) == 5 and all(isinstance(ref, str) for ref in row['references'])
            for row in rows
        ):
            raise ValueError('Invalid test predictions')
    except (OSError, ValueError):
        return []
    return rows


def make_handler(caption):
    inference = Lock()
    rows = load_test_rows()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, text, mime='text/plain'):
            if isinstance(text, bytes):
                body = text
            else:
                body = text.encode('utf-8')
                mime += '; charset=utf-8'
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                return self.reply(200, PAGE.read_text(encoding='utf-8'), 'text/html')
            if self.path == '/test-set':
                if not rows:
                    return self.reply(404, '未找到有效的测试结果。请按 README 准备 predictions.json 后重启服务。')
                return self.reply(200, json.dumps(rows, ensure_ascii=False), 'application/json')
            if self.path.startswith('/test-images/'):
                index = self.path.removeprefix('/test-images/')
                if index.isdecimal() and len(index) <= 6 and int(index) < len(rows):
                    path = IMAGES / rows[int(index)]['filename']
                    try:
                        if path.resolve().parent != IMAGES.resolve():
                            return self.reply(404, 'Not found')
                        data = path.read_bytes()
                    except OSError:
                        return self.reply(404, 'Image unavailable')
                    return self.reply(200, data, 'image/jpeg')
            self.reply(404, 'Not found')

        def do_POST(self):
            if self.path != '/caption':
                return self.reply(404, 'Not found')
            if self.headers.get('Content-Type') != 'application/octet-stream':
                return self.reply(415, '请使用页面选择图片。')
            try:
                size = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                return self.reply(400, '图片长度无效。')
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, '请使用 15 MB 以内的图片。')
            data = self.rfile.read(size)
            with inference:
                try:
                    with Image.open(BytesIO(data), formats=['JPEG', 'PNG', 'WEBP']) as source:
                        if source.width * source.height > 36_000_000:
                            return self.reply(413, '图片分辨率过高，请缩小后重试。')
                        image = ImageOps.exif_transpose(source)
                except (OSError, ValueError, Image.DecompressionBombError):
                    return self.reply(400, '无法读取图片，请选择有效的 JPG、PNG 或 WebP。')
                try:
                    result = caption(image)
                except Exception:
                    traceback.print_exc()
                    return self.reply(500, '生成失败，请重试或检查运行终端。')
            self.reply(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--siglip-weights', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    print('正在加载模型…', flush=True)
    try:
        caption = load_captioner(args.checkpoint, beam_size=3, siglip_weights=args.siglip_weights)
    except (OSError, ValueError) as error:
        parser.error(f'{error}，请按 README 准备模型。')
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(caption)) as server:
        print(f'打开 http://127.0.0.1:{server.server_port}/  ·  Ctrl+C 停止', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
