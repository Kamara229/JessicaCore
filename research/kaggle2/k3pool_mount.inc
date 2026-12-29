def pool_find(root, slug, name):
    options = [root/slug/name, *(root/'datasets').glob('*/'+slug+'/'+name)]
    if not any(x.is_file() for x in options):
        options = list(root.rglob(name))
    seen = {}
    for file in options:
        if not file.is_file():
            continue
        file = file.resolve(strict=True)
        if not file.is_relative_to(root):
            raise ValueError('unexpected input mount')
        st = file.stat()
        seen[st.st_dev, st.st_ino] = file
    if len(seen)>1:
        raise ValueError('ambiguous private input')
    return next(iter(seen.values()), None)


def mod_inputs():
    root=Path('/kaggle/input')
    for attempt in range(19):
        meta=pool_find(root, __CORE_SLUG__, 'kamara-modules.json')
        ple=pool_find(root, __PLE_SLUG__, 'ple.k37')
        if meta and ple:
            break
        if attempt==18:
            raise RuntimeError('private mounts missing: manifest=%s archive=%s'%(bool(meta),bool(ple)))
        if attempt%6==0:
            emit('pool_wait_mount',manifest=bool(meta),archive=bool(ple))
        time.sleep(5)
    if meta.stat().st_size!=1912 or ple.stat().st_size!=MOD_PLE_BYTES:
        raise ValueError('private input size')
    raw=meta.read_bytes()
    if hashlib.sha256(raw).hexdigest()!='c483f2ce975e877777aacbe60ef33c492f1ce37edbde024cd22c0527e9493cae':
        raise ValueError('unexpected manifest from run 52413052852')
    manifest=json.loads(raw)
    mod_validate(manifest)
    for part in manifest['parts']:
        file=meta.parent/part['name']
        if file.is_symlink() or not file.is_file() or file.stat().st_size!=part['bytes']:
            raise ValueError('missing or unexpected Pool module')
    return meta.parent,ple,manifest


