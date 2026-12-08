"""Prepare an image for 3D: background cutout (BiRefNet), AI depth map (Depth Anything V2).
usage: python prep.py <image> <outdir>"""
import sys, os, numpy as np, onnxruntime as ort
from PIL import Image
M = os.path.join(os.environ.get('IMG3D_HOME', '/opt/img3d'), 'models')
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def norm(img, size):
    a = np.asarray(img.convert('RGB').resize(size, Image.BICUBIC), np.float32) / 255.
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)

def main(src, out):
    os.makedirs(out, exist_ok=True)
    img = Image.open(src); img.load()
    img = img.convert('RGBA') if img.mode in ('RGBA', 'LA', 'P') else img.convert('RGB')
    m = max(img.size)
    if m > 1600:
        s = 1600 / m; img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    W, H = img.size
    rgb = img.convert('RGB'); rgb.save(f'{out}/color.png')
    # --- background mask
    has_alpha = img.mode == 'RGBA' and np.asarray(img)[..., 3].min() < 250
    if has_alpha:
        mask = np.asarray(img)[..., 3].astype(np.float32) / 255.
    else:
        s = ort.InferenceSession(f'{M}/birefnet/onnx/model.onnx')
        o = s.run(None, {'input_image': norm(rgb, (1024, 1024))})[0][0, 0]
        o = 1 / (1 + np.exp(-o))
        mask = np.asarray(Image.fromarray((o * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255.
    Image.fromarray((mask * 255).astype(np.uint8)).save(f'{out}/mask.png')
    cut = np.dstack([np.asarray(rgb), (mask * 255).astype(np.uint8)])
    Image.fromarray(cut, 'RGBA').save(f'{out}/cutout.png')
    # --- depth (relative; bigger = closer)
    s = ort.InferenceSession(f'{M}/da2/onnx/model.onnx')
    dw = 518; dh = max(14, round(518 * H / W / 14) * 14)
    d = s.run(None, {'pixel_values': norm(rgb, (dw, dh))})[0].squeeze()
    d = np.asarray(Image.fromarray(d.astype(np.float32)).resize((W, H), Image.BICUBIC))
    lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    Image.fromarray((d * 65535).astype(np.uint16)).save(f'{out}/depth16.png')
    Image.fromarray((d * 255).astype(np.uint8)).save(f'{out}/depth_preview.png')
    print(f'prep ok {W}x{H} bg_removed={"alpha" if has_alpha else "birefnet"}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
