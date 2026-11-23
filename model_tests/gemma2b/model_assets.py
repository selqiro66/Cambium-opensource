"""Restore missing checkpoint assets from this repository's GitHub Release."""
import hashlib
import json
import os
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path


class SafeRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        redirected = super().redirect_request(request, response, code, message, headers, url)
        if redirected is not None and request.host != redirected.host:
            redirected.remove_header('Authorization')
        return redirected


def open_request(request, timeout):
    # Use a verified CA bundle rather than the Windows certificate store, which
    # can contain entries that older Conda/OpenSSL builds cannot parse.
    import certifi
    context = ssl.create_default_context(cafile=os.environ.get('SSL_CERT_FILE') or certifi.where())
    return urllib.request.build_opener(
        SafeRedirects(), urllib.request.HTTPSHandler(context=context)
    ).open(request, timeout=timeout)


def github_token(username=None):
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if token:
        return token
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    # Multiple GitHub accounts may be saved locally. Prefer the repository
    # owner's existing sign-in, then fall back to the default collaborator.
    for account in ([username, None] if username else [None]):
        query = 'protocol=https\nhost=github.com\n'
        if account:
            query += f'username={account}\n'
        try:
            result = subprocess.run(['git', 'credential', 'fill'], input=query + '\n',
                                    text=True, capture_output=True, env=env, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if values.get('password'):
                return values['password']
    return None


def ensure_model_assets(bundle):
    bundle = Path(bundle).resolve()
    index = json.loads((bundle / 'release_assets.json').read_text(encoding='utf-8'))
    missing = [(relative, entry) for relative, entry in index['assets'].items() if not (bundle / relative).is_file()]
    if not missing:
        return
    token = github_token(index['repository'].split('/', 1)[0])
    headers = {'User-Agent': 'Cambium-checkpoint-download', 'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    api = f"https://api.github.com/repos/{index['repository']}/releases/tags/{index['tag']}"
    try:
        with open_request(urllib.request.Request(api, headers=headers), timeout=60) as response:
            release = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError('Cannot read checkpoint release. For a private repository, sign in with Git Credential Manager or set GITHUB_TOKEN with repository read access.') from None
    remote = {entry['name']: entry for entry in release['assets']}
    for relative, expected in missing:
        target = (bundle / relative).resolve()
        if not target.is_relative_to(bundle):
            raise ValueError('Asset destination must stay inside the model folder.')
        asset = remote.get(expected['name'])
        if asset is None or asset['size'] != expected['bytes']:
            raise RuntimeError(f'Missing or incomplete release asset: {expected["name"]}')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.download')
        if not asset['url'].startswith(f"https://api.github.com/repos/{index['repository']}/releases/assets/"):
            raise ValueError('Unexpected GitHub release asset API URL.')
        download_headers = dict(headers, Accept='application/octet-stream')
        print(f'Downloading {relative} ({expected["bytes"] / 1e9:.2f} GB)...', flush=True)
        with open_request(urllib.request.Request(asset['url'], headers=download_headers), timeout=120) as response:
            if 'json' in response.headers.get('Content-Type', ''):
                raise RuntimeError('GitHub returned asset metadata instead of checkpoint bytes.')
            digest = hashlib.sha256()
            size = 0
            with temporary.open('wb') as handle:
                while block := response.read(8 * 1024 * 1024):
                    handle.write(block)
                    digest.update(block)
                    size += len(block)
        if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f'Download checksum mismatch: {relative}')
        temporary.replace(target)


if __name__ == '__main__':
    ensure_model_assets(Path(__file__).resolve().parent)
