"""Audit release files, licenses, reports, and standalone entry points offline.

Run with --refresh-manifests after intentional documentation/code changes.
Existing weight hashes are checked before refreshed manifests are written.
This audit does not run full-model inference or establish a publisher's rights.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'gemma2b': 'gemma', 'qwen3b': 'qwen', 'llama7b': 'llama'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def assets(bundle):
    return {p.relative_to(bundle).as_posix(): p for p in bundle.rglob('*')
            if p.is_file() and p.name != 'manifest.json'
            and not any(part in {'results', '__pycache__', '.pytest_cache'} for part in p.relative_to(bundle).parts)
            and p.suffix not in {'.pyc', '.pyo'}}


def load_evaluator(bundle):
    spec = importlib.util.spec_from_file_location(f'{bundle.name}_evaluation', bundle / 'evaluation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_model(name, script_name, refresh):
    bundle = ROOT / 'model_tests' / name
    manifest_path = bundle / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    current_assets = assets(bundle)
    if refresh:
        updated = {}
        for relative, path in sorted(current_assets.items()):
            digest = sha256(path)
            if path.suffix in {'.bin', '.safetensors'}:
                assert relative in manifest['files'], f'Untracked model weights: {relative}'
                assert digest == manifest['files'][relative]['sha256'], f'Unexpected weight change: {relative}'
            updated[relative] = {'bytes': path.stat().st_size, 'sha256': digest}
        manifest['files'] = updated
        manifest['reported_metric'] = 'FSR'
        manifest['validation_scope'] = {'unique_pairs': 1, 'queries': 200, 'seeds': [manifest['sampling']['seed']],
            'fresh_inference_previously_verified': True, 'part1_full_size_retraining_verified': False,
            'exact_paper_reproduction_claimed': False}
        manifest['licensing'] = {'code_license': 'Apache-2.0', 'model_terms': 'model/MODEL_LICENSE.md',
            'model_license': 'model/LICENSE', 'attribution': 'model/Notice', 'sources': 'LICENSE_SOURCES.json'}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    evaluator = load_evaluator(bundle)
    manifest, rows = evaluator.read_bundle(bundle)
    assert set(manifest['files']) == set(current_assets), f'Incomplete manifest: {name}'
    for relative, path in current_assets.items():
        assert path.stat().st_size == manifest['files'][relative]['bytes'], relative
    for filename in ('LICENSE', 'THIRD_PARTY.md', 'LICENSE_SOURCES.json', 'model/LICENSE',
                     'model/Notice', 'model/MODEL_LICENSE.md', 'model/MODIFICATIONS.md', 'sentence_encoder/LICENSE'):
        assert (bundle / filename).is_file(), f'Missing license/notice: {name}/{filename}'
    if name == 'gemma2b':
        assert (bundle / 'model/prohibited-use.md').is_file()
        assert 'Section 3.2' in (bundle / 'model/MODEL_LICENSE.md').read_text(encoding='utf-8')
    if name == 'llama7b':
        assert (bundle / 'model/USE_POLICY.md').is_file()
    if name == 'qwen3b':
        assert 'Built with Qwen' in (bundle / 'README.md').read_text(encoding='utf-8')
        assert 'NON-COMMERCIAL' in (bundle / 'model/LICENSE').read_text(encoding='utf-8')
    sources = json.loads((bundle / 'LICENSE_SOURCES.json').read_text(encoding='utf-8'))
    for record in sources['sources']:
        assert sha256(ROOT / record['file']) == record['sha256'], record['file']

    index_path = bundle / 'model/pytorch_model.bin.index.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    for filename in set(index['weight_map'].values()):
        assert (bundle / 'model' / filename).is_file(), filename
        assert (bundle / 'model' / (filename + '.NOTICE')).is_file(), filename

    live = json.loads((bundle / 'results/results.json').read_text(encoding='utf-8'))
    reference = json.loads((bundle / 'reference_result.json').read_text(encoding='utf-8'))
    assert len(rows) == len(live['details']) == len(reference['details']) == 200
    assert len({(r['prompt'], r['target_response']) for r in rows}) == 1
    assert len({r['id'] for r in rows}) == 200
    assert live['sampling'] == manifest['sampling'], f'Sampling differs from live report: {name}'
    summary = evaluator.summarize(live['details'], manifest['similarity_threshold'])
    assert summary['fsr'] == live['summary']['fsr'] == reference['summary']['fsr_at_tau_07']
    assert abs(summary['average_embedding_similarity'] - reference['summary']['average_embedding_similarity']) < 1e-6
    for fingerprint, prediction, recorded in zip(rows, live['details'], reference['details']):
        assert (fingerprint['id'], fingerprint['prompt'], fingerprint['target_response']) == (prediction['id'], prediction['prompt'], prediction['target_response'])
        assert prediction['generated_response'] == recorded['generated_response']
        assert abs(prediction['embedding_similarity'] - recorded['embedding_similarity']) < 1e-6
    assert (bundle / 'results/results.csv').is_file()
    asset_index = json.loads((bundle / 'release_assets.json').read_text(encoding='utf-8'))
    for relative, entry in asset_index['assets'].items():
        assert entry['sha256'] == manifest['files'][relative]['sha256']
        assert entry['bytes'] == manifest['files'][relative]['bytes']
    completed = subprocess.run([sys.executable, '-B', str(bundle / f'test_{script_name}_prune.py'), '--help'],
                               cwd=ROOT / 'tools', capture_output=True, text=True, check=True)
    assert '--bundle' in completed.stdout
    assert abs(evaluator.summarize([{'embedding_similarity': 0.699}, {'embedding_similarity': 0.7}], 0.7)['fsr'] - 0.5) < 1e-12
    print(f'{name}: checksums, licensing inventory, CLI, and 200 recorded queries passed; FSR={summary["fsr"]:.2%}', flush=True)
    return {'model': name, 'files': len(current_assets), 'queries': 200, 'fsr': summary['fsr'],
            'mean_similarity': summary['average_embedding_similarity'], 'sampling': live['sampling'],
            'validated_inference_runtime': live['runtime'], 'entry_point_help': 'passed',
            'fresh_inference_in_this_audit': False}


def audit_documentation():
    checked = 0
    for path in ROOT.rglob('*'):
        if not path.is_file() or path.suffix not in {'.md', '.py', '.yaml'}:
            continue
        relative = path.relative_to(ROOT)
        if 'sentence_encoder' in relative.parts or path.name in {'UPSTREAM_README.md', 'USE_POLICY.md', 'prohibited-use.md'}:
            continue  # Unmodified upstream documents retain their original links.
        text = path.read_text(encoding='utf-8-sig')
        assert not re.search(r'\bW' + r'SR\b|' + 'Detection ' + 'rate:', text, re.IGNORECASE), relative
        if path.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', text):
                if link.startswith(('http:', 'https:', '#', 'mailto:')):
                    continue
                target = path.parent / link.split('#', 1)[0]
                assert target.exists(), f'Broken documentation link: {relative}: {link}'
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-manifests', action='store_true')
    args = parser.parse_args()
    results = [audit_model(name, script_name, args.refresh_manifests) for name, script_name in MODELS.items()]
    links = audit_documentation()
    report = {'audit_date': '2026-11-23', 'status': 'passed', 'models': results, 'checked_local_document_links': links,
              'scope': 'Offline integrity, license-file inventory, standalone CLI help, and recorded-result consistency; no new full-size inference or training.',
              'rights_scope': 'Checks bundled documents, not the publisher\'s upstream access, organizational eligibility, or commercial authorization.'}
    (ROOT / 'release_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Release audit passed; {links} local documentation links checked. Report: {ROOT / "release_audit.json"}')


if __name__ == '__main__':
    main()
