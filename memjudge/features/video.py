"""Video features: frozen V-JEPA 2 ViT-L over every causal window of every camera, cached per (episode, camera).

Window i covers (end_i - length, end_i] of the episode's WindowGrid; 16 frames spread evenly over it are decoded at
320x240, resized (squashed, not cropped, so wrist views keep their field of view) to 256x256 and encoded; the output
tokens are averaged into one 1024-d vector. Cache layout: <cache>/[<dataset>/]<encoder>/<grid>/<episode>_<camera>.npy
(float16, (n_windows, 1024)); ViFailback has no dataset folder (the original layout).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from memjudge.data.episodes import TaskEpisode, WindowGrid

DECODE_SIZE = (320, 240)  # decoded resolution (W, H); the encoder resizes down from here
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class VJEPA2:
    """(B, T, H, W, 3) uint8 clips -> (B, 1024) embeddings."""
    name = "vjepa2-l_f16"
    model_id = "facebook/vjepa2-vitl-fpc64-256"
    frames = 16

    def __init__(self, device):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_id).to(device).eval().half()
        self.device = device

    def __call__(self, clips) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            b, t = clips.shape[:2]
            x = clips.flatten(0, 1).to(self.device).permute(0, 3, 1, 2).float().div_(255)
            x = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
            m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
            s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
            x = ((x - m) / s).half()
            h = self.model.get_vision_features(pixel_values_videos=x.view(b, t, 3, 256, 256))
            return h.mean(1).float().cpu().numpy()


def grid_tag(g: WindowGrid) -> str:
    return f"L{g.length_s:g}_s{g.stride_s:g}_f{g.first_s:g}"


def cache_path(root, encoder_name, ep: TaskEpisode, camera) -> Path:
    sub = Path(root) if ep.dataset == "vifailback" else Path(root) / ep.dataset
    return sub / encoder_name / grid_tag(ep.grid) / f"{ep.index}_{camera}.npy"


def window_frames(ep: TaskEpisode, frames: int) -> np.ndarray:
    """(n_windows, frames) frame indices; each row lies inside its window and ends on its last frame."""
    ends = ep.end_frames
    starts = np.array([ep.grid.start(e, ep.fps) for e in ends])
    return np.round(np.linspace(starts, ends, frames, axis=1)).astype(int)


def _frames_from(c, s, first):
    """(index, frame) from the start, or from the keyframe before frame `first` (indices from timestamps)."""
    if first <= 0 or not s.average_rate or s.time_base is None:
        yield from enumerate(c.decode(s))
        return
    rate, tb, t0 = float(s.average_rate), s.time_base, s.start_time or 0
    c.seek(int(t0 + (first - 1) / rate / tb), stream=s, backward=True, any_frame=False)
    for fr in c.decode(s):
        if fr.pts is not None:
            yield round(float((fr.pts - t0) * tb) * rate), fr


def decode(video: Path, wanted: np.ndarray, size=DECODE_SIZE, seek=False) -> dict[int, np.ndarray]:
    """Decode the wanted frames at `size` (W, H; None = native resolution). A few ViFailback videos have corrupt
    packets or fewer decodable frames than their metadata says; missing frames then repeat the nearest earlier one.
    seek: start at the keyframe before the first wanted frame (frame-exact for constant frame rate videos; used for
    the VLM case images, where it is much faster on AgiBot's long videos)."""
    import av

    wanted_set, last, got = set(wanted.tolist()), int(wanted.max()), {}
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        try:
            for i, fr in _frames_from(c, s, int(wanted.min()) if seek else 0):
                if i in wanted_set:
                    got[i] = (fr.to_ndarray(format="rgb24") if size is None else
                              fr.to_ndarray(format="rgb24", width=size[0], height=size[1]))
                if i >= last:
                    break
        except av.error.InvalidDataError:
            print(f"[decode] corrupt data in {video}, kept {len(got)}/{len(wanted_set)} frames", flush=True)
    if not got:
        raise RuntimeError(f"{video}: no decodable frames")
    for i in sorted(wanted_set - got.keys()):
        earlier = [k for k in got if k <= i]
        got[i] = got[max(earlier)] if earlier else got[min(got)]
    return got


def _clips(ep: TaskEpisode, camera, frames):
    """(n_windows, frames, H, W, 3) uint8 for one video."""
    idx = window_frames(ep, frames)
    got = decode(ep.videos[camera], np.unique(idx))
    return np.stack([np.stack([got[f] for f in row]) for row in idx])


def extract(encoder, episodes, cache: Path, batch=32, workers=12, log=print):
    """Embed every window of every (episode, camera) that is not cached yet."""
    import torch
    from torch.utils.data import DataLoader

    items = [(e, c) for e in episodes for c in e.cameras if not cache_path(cache, encoder.name, e, c).exists()]

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            return i, torch.from_numpy(_clips(*items[i], encoder.frames))

    log(f"[extract {encoder.name}] {len(items)} videos to encode")
    loader = DataLoader(Clips(), batch_size=None, num_workers=workers, prefetch_factor=1 if workers else None)
    for n, (i, clips) in enumerate(loader):
        out = np.concatenate([encoder(clips[j:j + batch]) for j in range(0, len(clips), batch)])
        ep, cam = items[i]
        p = cache_path(cache, encoder.name, ep, cam)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, out.astype(np.float16))
        if n % 100 == 0:
            log(f"[extract {encoder.name}] {n}/{len(items)}")
