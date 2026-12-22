#!/usr/bin/env python3
"""Updates sha256 & contentSize in croissant.json and regenerates checksums.sha256."""
import hashlib, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    # 1. Update sha256 & contentSize in croissant.json for every cr:FileObject
    cr_path = os.path.join(ROOT, 'croissant.json')
    if os.path.exists(cr_path):
        cr = json.load(open(cr_path, encoding='utf-8'))
        for dist in cr.get('distribution', []):
            if dist.get('@type') == 'cr:FileObject':
                rel = dist['contentUrl']
                fp = os.path.join(ROOT, rel)
                dist['sha256'] = sha256_file(fp)
                dist['contentSize'] = f"{os.path.getsize(fp)} B"
        with open(cr_path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(cr, f, ensure_ascii=False, indent=2)
            f.write('\n')

    # 2. Generate checksums.sha256 for all release files (data, schemas, baselines, examples, scripts, croissant.json)
    targets = []
    for sub in ('data', 'schemas', 'baselines', 'examples', 'scripts'):
        sp = os.path.join(ROOT, sub)
        if not os.path.isdir(sp): continue
        for fn in sorted(os.listdir(sp)):
            if fn.endswith('.pyc') or fn == '__pycache__': continue
            fp = os.path.join(sp, fn)
            if os.path.isfile(fp):
                targets.append(os.path.relpath(fp, ROOT).replace(os.sep, '/'))
    for top in ('croissant.json', 'LICENSE', 'CITATION.cff'):
        if os.path.isfile(os.path.join(ROOT, top)):
            targets.append(top)
    targets = sorted(set(targets))

    lines = [f"{sha256_file(os.path.join(ROOT, rel))}  {rel}" for rel in targets]
    with open(os.path.join(ROOT, 'checksums.sha256'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"[OK] Updated croissant.json + checksums.sha256 ({len(lines)} files)")

if __name__ == '__main__':
    main()
