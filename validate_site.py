#!/usr/bin/env python3
"""Validate the deployable atlas, including its lazy evidence and compute links."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit, unquote


def validate(site):
    manifest = json.loads((site / 'site-manifest.json').read_text())['files']
    actual = {p.relative_to(site).as_posix() for p in site.rglob('*') if p.is_file()}
    assert actual == set(manifest) | {'site-manifest.json'}, 'Unexpected or missing deployed files'
    for name, digest in manifest.items():
        file = site / name
        assert not file.is_symlink(), f'Symlink in export: {name}'
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, f'Out-of-date manifest: {name}'

    def local(url):
        parsed = urlsplit(url)
        if parsed.scheme or parsed.netloc or not parsed.path:
            return
        file = (site / unquote(parsed.path).lstrip('/')).resolve()
        file.relative_to(site)
        assert file.is_file(), f'Broken local asset or link: {url}'

    class Links(HTMLParser):
        def handle_starttag(self, tag, attributes):
            for key, value in attributes:
                if key in ('src', 'href') and value:
                    local(value)

    html = (site / 'index.html').read_text()
    Links().feed(html)
    assert '{{' not in html and '{%' not in html, 'Unrendered Jekyll template'
    for section in ('history-section', 'compute-section', 'selected-model-section', 'statistics-section', 'modules-section', 'selection-criteria', 'compute-code-section'):
        assert f'id="{section}"' in html, f'Missing interactive section: {section}'
    data_dir = site / 'assets/data/open_weight_models_on_261016'
    sources = json.loads((data_dir / 'compute_sources.json').read_text())['files']
    assert {s['name'] for s in sources} == {'flops_estimate.py', 'build_model_flops.py'}
    for source in sources:
        assert 'code' not in source, 'Standalone source must be loaded from its Python file'
        local(source['url'])
        assert urlsplit(source['url']).path == source['name'], 'Unexpected Python source path'
        compile((site / source['name']).read_text(), source['name'], 'exec')
    model_text = (data_dir / 'model_evolution_data.js').read_text()
    for image in re.findall(r'"src":\s*"(/assets/images/[\w/.-]+)"', model_text):
        local(image)
    for statistics in re.findall(r'"statisticsPath":\s*"(/assets/data/[\w/.-]+\.json)"', model_text):
        local(statistics)
    for statistics in set(re.findall(r'/assets/data/open_weight_models_on_261016/checkpoint_stats/[\w.-]+\.json', model_text)):
        local(statistics)
    flops_text = (data_dir / 'model_flops_data.js').read_text()
    for path in re.findall(r'"inputPath":\s*"([^"]+)"', flops_text):
        local('assets/data/open_weight_models_on_261016/' + path)
    for path in data_dir.rglob('*.json'):
        json.loads(path.read_text())
    js_files = list((site / 'assets/images/open_weight_models_on_261016').glob('*.js'))
    js_files += list(data_dir.glob('*.js'))
    for path in js_files:
        subprocess.run(['node', '--check', str(path)], check=True, capture_output=True)
    print(f'Validated {len(manifest)} exported files, {len(js_files)} JavaScript modules, local assets and compute-input links.')


if __name__ == '__main__':
    validate(Path(__file__).resolve().parent / 'site')
