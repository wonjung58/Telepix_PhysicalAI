from pathlib import Path
here=Path(__file__).resolve().parent
__file__=str(here.parent/'submission/peg-in-hole/step85/render.py')
src=Path(__file__).read_text(encoding='utf-8-sig')
assert src.count("root/'step85/infer.py'")==1
exec(src.replace("root/'step85/infer.py'","here/'control_infer.py'"))

