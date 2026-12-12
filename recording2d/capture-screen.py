import base64
import io
import json
from queue import Full, Queue
import sys
from threading import Event, Thread
import time

import mss
from PIL import Image


INTERVAL = 0.3


def encode_screen(image):
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    with io.BytesIO() as output:
        image.save(output, format="JPEG", quality=80, optimize=True)
        return output.getvalue()


def encode_shot(shot):
    return encode_screen(Image.frombytes('RGB', shot.size, shot.bgra, 'raw', 'BGRX'))


def grab_screen(screen, monitor):
    before = time.time_ns()
    shot = screen.grab(monitor)
    return round((before + time.time_ns()) / 2_000_000), shot


def send(message):
    print(json.dumps(message), flush=True)


def encode_frames(work):
    while (item := work.get()) is not None:
        segment, at, shot, error = item
        if shot is None:
            send({'segment': segment, 'done': True, 'error': error})
            continue
        try:
            jpeg = encode_shot(shot)
            send({'segment': segment, 'at': at, 'jpeg': base64.b64encode(jpeg).decode('ascii')})
        except Exception as exc:
            send({'segment': segment, 'done': True, 'error': str(exc)})


def capture_frames(segment, limit, stop, work):
    error = None
    try:
        factory = getattr(mss, "MSS", None) or mss.mss
        with factory() as screen:
            monitor = screen.monitors[1]
            next_t = time.perf_counter()
            for _ in range(limit):
                if stop.wait(max(0, next_t - time.perf_counter())):
                    break
                at, shot = grab_screen(screen, monitor)
                work.put_nowait((segment, at, shot, None))
                next_t += INTERVAL
                now = time.perf_counter()
                # Drop missed deadlines instead of taking a burst of back-to-back pictures.
                if now >= next_t:
                    next_t += (int((now - next_t) / INTERVAL) + 1) * INTERVAL
    except Full:
        error = 'JPEG encoder queue is full'
    except Exception as exc:
        error = str(exc)
    finally:
        work.put((segment, None, None, error))


def main():
    work = Queue(maxsize=16)
    encoder = Thread(target=encode_frames, args=(work,))
    encoder.start()
    active, thread, stop = None, None, None
    try:
        for line in sys.stdin:
            command = json.loads(line)
            if command['op'] == 'stop':
                if command['segment'] == active:
                    stop.set()
                continue
            if command['op'] != 'start' or not 1 <= command['limit'] <= 300:
                raise ValueError('Invalid capture command')
            if thread is not None:
                stop.set()
                thread.join()
            active = command['segment']
            stop = Event()
            thread = Thread(target=capture_frames, args=(active, command['limit'], stop, work))
            thread.start()
    finally:
        if thread is not None:
            stop.set()
            thread.join()
        work.put(None)
        encoder.join()


if __name__ == "__main__":
    main()
