from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'sim.py').read_text(encoding='utf-8-sig')
exec(src.replace("['mean','act','swap']","['linear']").replace("'commands.npz'","'linear.npz'"))

