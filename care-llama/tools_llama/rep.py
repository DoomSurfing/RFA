def rep(path, old, new, count=1):
    s = open(path).read(); n = s.count(old)
    assert n == count, f"{path}: expected {count} match(es) of {old[:70]!r}, found {n}"
    open(path, "w").write(s.replace(old, new)); print("patched", path)
