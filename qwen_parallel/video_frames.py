"""Decode original-resolution frames using the historical timestamp selection."""
import av
from qwen_retrain.data import frame_indices


def raw_clip(row):
    frames,times=[],[]
    with av.open(row['path']) as container:
        stream=container.streams.video[0]
        container.seek(int(row['start']/stream.time_base),stream=stream,backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:raise ValueError('Video frame has no timestamp')
            t=float(frame.pts*frame.time_base)
            if t>row['end']:break
            if t>=row['start']:
                frames.append(frame.to_image());times.append(t)
    ix=frame_indices(times,row['start'],row['end'],8)
    return [frames[i] for i in ix],[times[i] for i in ix]
