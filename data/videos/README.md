# Test Videos

Place test videos in this directory for processing with the traffic sign recognition system.

## Supported Formats

- MP4
- AVI
- MOV
- MKV
- WebM

## Usage

```bash
# Process a video file
./traffic-sign-recognition data/videos/test.mp4 output.mp4

# Extract frames for analysis
python tools/export_frames.py data/videos/test.mp4 extracted_frames/
```

## Recommended Video Properties

- **Resolution**: 720p or higher for best results
- **Frame Rate**: 15-60 FPS
- **Codec**: H.264 recommended
- **Duration**: Any length supported

## Content Guidelines

- Videos should contain clear views of traffic signs
- Avoid excessive motion blur
- Good lighting conditions preferred
- Dashboard camera footage ideal