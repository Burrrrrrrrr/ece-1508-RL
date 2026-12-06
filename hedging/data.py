"""Join a market tape to already published risk inputs for the same request and instant."""
from .core import civil, load_frames, read_events


def events_with_frames(event_file, frame_file):
    frames = {}
    for frame in load_frames(frame_file):
        key = (frame.request_id, civil(frame.asof))
        if key in frames:
            raise ValueError(f"Duplicate market frame for {key}")
        frames[key] = frame
    for event in read_events(event_file):
        if event.get("decision"):
            key = (event["request_id"], civil(event["at"]))
            if key in frames:
                event = {**event, "market_frame": frames[key]}
        yield event
