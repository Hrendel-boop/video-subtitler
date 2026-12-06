import argparse
import json
import re
import subprocess
from pathlib import Path


TIME_PATTERN = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def parse_time(value):
    match = TIME_PATTERN.fullmatch(value.strip())

    if not match:
        raise ValueError(f"Некорректный формат времени: {value}")

    hours, minutes, seconds, milliseconds = map(int, match.groups())

    return (
        hours * 3600
        + minutes * 60
        + seconds
        + milliseconds / 1000
    )


def format_ass_time(seconds):
    total_cs = max(0, round(seconds * 100))

    hours = total_cs // 360000
    minutes = (total_cs % 360000) // 6000
    secs = (total_cs % 6000) // 100
    centiseconds = total_cs % 100

    return f"{hours}:{minutes:02}:{secs:02}.{centiseconds:02}"


def escape_ass_text(text):
    return str(text).replace("{", "（").replace("}", "）").replace("\n", r"\N")


def read_srt(path, offset):
    content = Path(path).read_text(encoding="utf-8-sig")
    subtitles = []

    blocks = re.split(r"\n\s*\n", content.strip())

    for block in blocks:
        lines = block.strip().splitlines()

        if len(lines) < 3:
            continue

        time_line = next(
            (line for line in lines if "-->" in line),
            None
        )

        if time_line is None:
            continue

        start_text, end_text = time_line.split("-->", 1)

        start = parse_time(start_text) + offset
        end = parse_time(end_text.strip()) + offset

        text_start = lines.index(time_line) + 1
        subtitle_text = r"\N".join(
            escape_ass_text(line.strip())
            for line in lines[text_start:]
            if line.strip()
        )

        if subtitle_text and end > start:
            subtitles.append({
                "start": start,
                "end": end,
                "text": subtitle_text
            })

    return subtitles


def read_events(path, offset):
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    events = []

    for item in data:
        label = item.get("label", "")

        # Речь уже обрабатывается Whisper.
        if label == "Speech":
            continue

        start = float(item["start"]) + offset
        end = float(item["end"]) + offset

        if end <= start:
            continue

        events.append({
            "start": start,
            "end": end,
            "label": escape_ass_text(label)
        })

    return sorted(events, key=lambda event: event["start"])


def get_video_resolution(video_path):
    if not video_path:
        return 1920, 1080

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            str(video_path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    width, height = map(int, result.stdout.strip().split("x"))
    return width, height


def assign_lanes(events):
    lane_ends = []

    for event in events:
        lane = 0

        while lane < len(lane_ends) and lane_ends[lane] > event["start"]:
            lane += 1

        if lane == len(lane_ends):
            lane_ends.append(event["end"])
        else:
            lane_ends[lane] = event["end"]

        event["lane"] = lane

    return events


def create_ass(srt_path, events_path, output_path, video_path=None, offset=0):
    subtitles = read_srt(srt_path, offset)
    events = assign_lanes(read_events(events_path, offset))

    width, height = get_video_resolution(video_path)

    subtitle_size = max(24, round(height * 0.055))
    event_size = max(18, round(height * 0.035))
    event_spacing = round(event_size * 1.55)

    header = f"""[Script Info]
Title: Combined subtitles
ScriptType: v4.00+
WrapStyle: 2
ScaledBorderAndShadow: yes
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{subtitle_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,50,50,{round(height * 0.045)},1
Style: SoundEvent,Arial,{event_size},&H0000D7FF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,2,1,9,35,35,35,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    dialogue_lines = []

    for subtitle in subtitles:
        dialogue_lines.append(
            f"Dialogue: 0,{format_ass_time(subtitle['start'])},"
            f"{format_ass_time(subtitle['end'])},Default,,0,0,0,,"
            f"{subtitle['text']}"
        )

    for event in events:
        y = 35 + event["lane"] * event_spacing
        position = f"{{\\an9\\pos({width - 35},{y})}}"

        dialogue_lines.append(
            f"Dialogue: 1,{format_ass_time(event['start'])},"
            f"{format_ass_time(event['end'])},SoundEvent,,0,0,0,,"
            f"{position}{event['label']}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        header + "\n".join(dialogue_lines) + "\n",
        encoding="utf-8-sig"
    )

    print(f"Whisper subtitles: {len(subtitles)}")
    print(f"PANNs sound events: {len(events)}")
    print(f"Video resolution: {width}x{height}")
    print(f"ASS file created: {output_path}")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine Whisper subtitles and PANNs sound events."
    )

    parser.add_argument("srt", help="Path to Whisper SRT file")
    parser.add_argument("events", help="Path to PANNs JSON file")
    parser.add_argument("output", help="Path to output ASS file")
    parser.add_argument("--video", help="Source video for resolution detection")
    parser.add_argument(
        "--offset",
        type=float,
        default=0,
        help="Time offset in seconds for a processed video segment"
    )

    args = parser.parse_args()

    create_ass(
        args.srt,
        args.events,
        args.output,
        video_path=args.video,
        offset=args.offset
    )
