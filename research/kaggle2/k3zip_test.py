from k3zip_codec import *
import tempfile
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"sample.k35";x=np.random.default_rng(42).normal(size=(120,160)).astype(np.float32)
    for dim,bits in ((2,6),(2,5),(4,8),(4,6),(4,5),(8,8)):
        book=train_zip(x,dim,bits)
        r=zip_pack(p,np.arange(120),x,book,bits)
        a=read_zip_row(p,42)
        assert np.isfinite(a).all() and len(a)==160 and r["bytes"]==p.stat().st_size
        assert r["dense_payload_bpp"]==8*(2+((160//dim)*bits+7)//8)/160
print("K35 archive encode/decode checks passed")
