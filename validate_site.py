#!/usr/bin/env python3
"""Validate the deployable atlas, including its lazy evidence and compute links."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, urlsplit, unquote


def validate(site):
    site = site.resolve()
    manifest = json.loads((site / 'site-manifest.json').read_text())['files']
    actual = {p.relative_to(site).as_posix() for p in site.rglob('*') if p.is_file()}
    assert actual == set(manifest) | {'site-manifest.json'}, 'Unexpected or missing deployed files'
    for name, digest in manifest.items():
        file = site / name
        assert not file.is_symlink(), f'Symlink in export: {name}'
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, f'Out-of-date manifest: {name}'

    linked = set()

    def local(url, base=site):
        parsed = urlsplit(url)
        if parsed.scheme or parsed.netloc or not parsed.path:
            return
        path = unquote(parsed.path)
        if path.startswith('/'):
            base = site
        key = (base / path.lstrip('/')).resolve().relative_to(site).as_posix()
        assert key in manifest, f'Broken local link from {base.relative_to(site)}: {url}'
        version = parse_qs(parsed.query).get('v')
        if version:
            assert version == [manifest[key][:12]], f'Stale URL version: {url}'
        linked.add(key)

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
    js_dir = site / 'assets/js'
    data_dir = site / 'assets/data'
    assert not any(p.is_symlink() for p in site.rglob('*')), 'Symlink in export'

    sources = json.loads((data_dir / 'compute_sources.json').read_text())['files']
    assert {s['name'] for s in sources} == {'flops_estimate.py', 'build_model_flops.py'}
    for source in sources:
        assert 'code' not in source, 'Standalone source must be loaded from its Python file'
        local(source['url'])
        assert urlsplit(source['url']).path == source['name'], 'Unexpected Python source path'
        compile((site / source['name']).read_text(), source['name'], 'exec')
    js_files = list(js_dir.glob('*.js'))
    assert js_files, 'Missing JavaScript modules'
    for file in js_files:
        assert file.relative_to(site).as_posix() in linked, f'Unlinked script: {file.name}'
        subprocess.run(['node', '--check', str(file)], check=True)
        for url in set(re.findall(r'(?<![\w:./-])/(?:assets|docs)/[\w./-]+\.(?:json|png|jpg|webp|svg|md)\b', file.read_text())):
            local(url)
    for file in (site / 'assets/css').glob('*.css'):
        assert file.relative_to(site).as_posix() in linked, f'Unlinked stylesheet: {file.name}'
        for url in re.findall(r'''url\(\s*['"]?([^'"\s)]+)''', file.read_text()):
            local(url, file.parent)
    for file in (site / 'docs').glob('*.md'):
        for url in re.findall(r'\]\(([^\s()]+\.(?:md|json|js|py|png|svg)(?:#[^)]*)?)\)', file.read_text()):
            local(url, file.parent)
    for file in data_dir.rglob('*.json'):
        json.loads(file.read_text())

    def bundle(filename):
        text = (js_dir / filename).read_text()
        payload = re.split(r'\bconst data\s*=\s*', text, maxsplit=1)[1]
        return json.JSONDecoder().raw_decode(payload)[0]

    inspector = bundle('model_compute_inspector_data.js')
    assert inspector['files'] == sources, 'Compute inspector has stale Python URLs'
    chart = bundle('model_flops_data.js')
    assert chart == json.loads((data_dir / 'model_flops_data.json').read_text()), 'Stale chart bundle'
    chart_js = (js_dir / 'model_evolution_compute.js').read_text()
    assert '/assets/data/${escape(p.inputPath)}' in chart_js, 'Review the chart input URL'
    for path in re.findall(r'"inputPath":\s*"([^"]+)"', json.dumps(chart)):
        local('assets/data/' + path)
    configs = json.loads((data_dir / 'model_flops_configs.json').read_text())['models']
    assert configs and {m['id']: m for m in configs} == inspector['inputs'], 'Stale inspector inputs'
    for model in configs:
        path = 'assets/data/compute_inputs/' + model['id'] + '.json'
        local('/' + path)
        assert json.loads((site / path).read_text()) == model, f'Stale compute input: {path}'
    for path in manifest:
        if path.startswith(('assets/images/', 'assets/data/checkpoint_stats/')):
            assert path in linked, f'Unlinked figure or dataset: {path}'
    print(f'Validated {len(manifest)} files, {len(js_files)} JavaScript modules, '
          f'{len(linked)} local link targets and {len(configs)} model inputs.')


if __name__ == '__main__':
    validate(Path(__file__).resolve().parent / 'site')
