"""Deploy origin/main to PythonAnywhere: upload changed files, reload, check, roll back on failure.

    git fetch origin main && python deploy.py          # changed files only
    python deploy.py --dry-run                         # just list what would change
    python deploy.py --force                           # re-upload everything and reload

Needs an API token (PythonAnywhere > Account > API token) in PYTHONANYWHERE_TOKEN.
Never commit the token. In a Claude cloud session it is added by the network proxy.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

USER = "yianhe"
SITE = f"{USER}.pythonanywhere.com"
API = f"https://www.pythonanywhere.com/api/v0/user/{USER}"
REMOTE_DIR = f"/home/{USER}/mysite"
# What the server loads at runtime. A new word list also needs the pattern
# matrix rebuilt on the server, so validated__words.csv is left out on purpose.
FILES = ["flask_app.py", "wordle_solver.py", "wordle_fast.py", "word_priors.csv"]


def call(method: str, url: str, body: bytes | None = None, content_type: str = "") -> bytes:
    request = urllib.request.Request(url, data=body, method=method)
    request.add_header("Authorization", f"Token {os.environ.get('PYTHONANYWHERE_TOKEN', 'proxy-injected')}")
    if content_type:
        request.add_header("Content-Type", content_type)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(name: str) -> bytes | None:
    try:
        return call("GET", f"{API}/files/path{REMOTE_DIR}/{name}")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def upload(name: str, content: bytes) -> None:
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="content"; filename="{name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    call("POST", f"{API}/files/path{REMOTE_DIR}/{name}", body, f"multipart/form-data; boundary={boundary}")


def reload_site() -> None:
    call("POST", f"{API}/webapps/{SITE}/reload/", b"")


def healthy() -> bool:
    """The site answers a normal hint request."""
    for _ in range(6):
        try:
            url = f"https://{SITE}/get-hint-multi/raise00001"
            with urllib.request.urlopen(url, timeout=60) as response:
                reply = json.load(response)
            return len(reply["hint"]) == 5 and reply["possible_choices"] > 0
        except (OSError, ValueError, KeyError) as error:
            print(f"  not ready: {error}")
            time.sleep(5)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    new = {f: subprocess.check_output(["git", "show", f"origin/main:{f}"]) for f in FILES}
    old = {f: download(f) for f in FILES}
    changed = [f for f in FILES if args.force or new[f] != old[f]]
    print("to upload:", ", ".join(changed) or "nothing, already up to date")
    if args.dry_run or not changed:
        sys.exit()

    try:
        for name in changed:
            upload(name, new[name])
            if download(name) != new[name]:
                raise RuntimeError(f"{name} did not upload correctly")
        reload_site()
        if not healthy():
            raise RuntimeError("site is not answering after the reload")
    except Exception as error:
        print(f"FAILED: {error}\nrestoring the previous files")
        for name in changed:
            if old[name] is not None:
                upload(name, old[name])
        reload_site()
        sys.exit("rolled back, site " + ("is working" if healthy() else "is STILL DOWN"))
    print("deployed, site is working")
