"""Single-image -> full 3D mesh with TripoSR (CPU). usage: python object3d.py <workdir> <out.glb> [resolution]"""
import sys, os, time, numpy as np, torch
from PIL import Image
here = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get('IMG3D_HOME', '/opt/img3d')
sys.path.insert(0, os.path.join(R, 'triposr'))
from tsr.system import TSR

work, out = sys.argv[1], sys.argv[2]; res = int(sys.argv[3]) if len(sys.argv) > 3 else 256
torch.set_num_threads(os.cpu_count())
cut = Image.open(f'{work}/cutout.png').convert('RGBA')
a = np.asarray(cut).astype(np.float32) / 255.
ys, xs = np.nonzero(a[..., 3] > 0.5)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
crop = a[y0:y1 + 1, x0:x1 + 1]
# square-pad so the object fills ~85% of the frame on gray (TripoSR's expected input)
s = int(max(crop.shape[:2]) / 0.85); canvas = np.zeros((s, s, 4), np.float32)
oy, ox = (s - crop.shape[0]) // 2, (s - crop.shape[1]) // 2
canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
rgb = canvas[..., :3] * canvas[..., 3:] + 0.5 * (1 - canvas[..., 3:])
img = Image.fromarray((rgb * 255).astype(np.uint8)).resize((512, 512), Image.LANCZOS)
img.save(f'{work}/triposr_input.png')

t = time.time()
mdir = os.path.join(R, 'models', 'triposr')
model = TSR.from_pretrained(mdir, config_name='config.yaml', weight_name='model.ckpt')
model.renderer.set_chunk_size(8192); model.to('cpu')
with torch.no_grad():
    codes = model([img], device='cpu')
    mesh = model.extract_mesh(codes, resolution=res)[0]
# keep the largest piece only (drop floating specks)
parts = mesh.split(only_watertight=False)
if len(parts) > 1:
    mesh = max(parts, key=lambda m: len(m.faces))
from tsr.utils import to_gradio_3d_orientation
mesh = to_gradio_3d_orientation(mesh)  # TripoSR is Z-up; glTF wants Y-up, front toward +Z
vc = mesh.visual.vertex_colors.astype(np.float32)
vc[:, :3] = ((vc[:, :3] / 255.) ** 2.2) * 255.  # glTF vertex colors are linear
mesh.visual.vertex_colors = np.clip(vc, 0, 255).astype(np.uint8)
mesh.export(out)
print(f'object ok {len(mesh.vertices)} verts in {time.time() - t:.0f}s')
