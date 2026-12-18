from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import sys
from threading import Thread

from PIL import Image
import pytest

from scripts import caption_web


@pytest.fixture
def request_page(tmp_path, monkeypatch, request):
    monkeypatch.setattr(caption_web, 'PREDICTIONS', tmp_path / 'predictions.json')
    monkeypatch.setattr(caption_web, 'IMAGES', tmp_path)
    if hasattr(request, 'param'):
        caption_web.PREDICTIONS.write_text(json.dumps(request.param))

    def caption(image):
        return f'{image.width} by {image.height}'

    with ThreadingHTTPServer(('127.0.0.1', 0), caption_web.make_handler(caption)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def send(path, data=None):
            client = HTTPConnection(*server.server_address, timeout=5)
            try:
                client.request('GET' if data is None else 'POST', path, data,
                               {'Content-Type': 'application/octet-stream'})
                response = client.getresponse()
                body = response.read()
                return response.status, body if response.getheader('Content-Type') == 'image/jpeg' else body.decode()
            finally:
                client.close()

        try:
            yield send
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize('request_page', [[
    {'filename': 'one.jpg', 'references': ['ref'] * 5, 'generated': 'a saved caption'},
    {'filename': 'two.jpg', 'references': ['ref'] * 5, 'generated': 'no photo'},
]], indirect=True)
def test_browse_saved_results_and_original_image(request_page, tmp_path):
    Image.new('RGB', (8, 4)).save(tmp_path / 'one.jpg')
    status, data = request_page('/test-set')
    assert status == 200 and json.loads(data)[0]['generated'] == 'a saved caption'
    assert request_page('/test-images/0') == (200, (tmp_path / 'one.jpg').read_bytes())
    for index in ['1', '2', '-1', 'one.jpg']:
        assert request_page('/test-images/' + index)[0] == 404


def test_page_accepts_successive_images_and_respects_exif(request_page):
    assert request_page('/test-set')[0] == 404
    status, page = request_page('/')
    assert status == 200 and 'id="preview"' in page
    for orientation, expected in [(1, '8 by 4'), (6, '4 by 8')]:
        data = BytesIO()
        exif = Image.Exif()
        exif[274] = orientation
        Image.new('RGB', (8, 4)).save(data, 'JPEG', exif=exif)
        assert request_page('/caption', data.getvalue()) == (200, expected)


def test_invalid_uploads_do_not_reach_model(request_page, monkeypatch):
    assert request_page('/caption', b'not an image')[0] == 400
    monkeypatch.setattr(caption_web, 'MAX_BYTES', 4)
    assert request_page('/caption', b'12345')[0] == 413
    assert request_page('/missing')[0] == 404


@pytest.mark.parametrize(('options', 'message'), [
    (['--checkpoint', 'decoder.safetensors'], '--siglip-weights is required'),
    (['--checkpoint', 'best.pt', '--siglip-weights', 'model.safetensors'], '--siglip-weights is only for'),
])
def test_web_checks_checkpoint_options_before_loading(monkeypatch, capsys, options, message):
    monkeypatch.setattr(sys, 'argv', ['caption_web', *options])
    with pytest.raises(SystemExit) as error:
        caption_web.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
