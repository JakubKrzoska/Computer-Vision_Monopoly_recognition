import cv2 as cv
from tqdm import tqdm

FRAME_SIZE = (1280, 720)

def video_info(path):
  cap = cv.VideoCapture(str(path))
  if not cap.isOpened():
    raise FileNotFoundError(f'Cannot open video: {path}')

  fps = cap.get(cv.CAP_PROP_FPS)
  n_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
  width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
  height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
  cap.release()
  return {"fps": fps, "n_frames": n_frames, "width": width,
            "height": height, "duration_s": round(n_frames / fps, 1)}

def frame_time(frame_idx, fps):
  return frame_idx / fps

def read_frame(path, frame_idx, size=FRAME_SIZE):
  cap = cv.VideoCapture(str(path))
  cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)
  ok, frame = cap.read()
  cap.release()
  if not ok:
    raise ValueError(f'Cannot read frame {frame_idx} from {path}')
  return cv.resize(frame, size, interpolation=cv.INTER_AREA)

# ============== Krok 1 - Pętla po klatkach i zapis wideo ==============

def process_video(in_path, out_path, process_frame, step=1, out_size=FRAME_SIZE):
  cap = cv.VideoCapture(str(in_path))
  if not cap.isOpened():
    raise FileNotFoundError(f'Cannot open video: {in_path}')
  fps = cap.get(cv.CAP_PROP_FPS)
  n_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

  fourcc = cv.VideoWriter_fourcc(*'mp4v')
  writer = cv.VideoWriter(str(out_path), fourcc, fps / step, out_size)

  for idx in tqdm(range(n_frames)):
    if not cap.grab():
      break
    if idx % step != 0:
      continue
    _, frame = cap.retrieve()
    t = frame_time(idx, fps)
    out = process_frame(frame, idx, t)
    out = cv.resize(out, out_size, interpolation=cv.INTER_AREA)
    cv.putText(out, f'{t:.1f} s', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    writer.write(out)

  cap.release()
  writer.release()