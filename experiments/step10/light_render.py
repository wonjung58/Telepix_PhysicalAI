from pathlib import Path
here=Path(__file__).resolve().parent
__file__=str(here.parent/'submission/peg-in-hole/step85/render.py')
src=Path(__file__).read_text(encoding='utf-8-sig')
src=src.replace("root/'step85/infer.py'","here/'light_infer.py'")
src=src.replace("buf=sys.stdin.buffer.read(77*8)","mode=sys.stdin.buffer.read(1);buf=sys.stdin.buffer.read(77*8)").replace("proc.stdin.write(buf[:56])","proc.stdin.write(mode+buf[:56])")
assert "mode+buf" in src
exec(src)

