#!/usr/bin/env python3
"""
Evaluation script for traffic sign recognition results.
Analyzes JSON output and provides performance metrics.
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from pathlib import Path

def load_results(json_path):
    """Load detection results from JSON file."""
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        return None

def analyze_detections(data):
    """Analyze detection statistics."""
    detections = data.get('detections', [])
    metadata = data.get('metadata', {})
    summary = data.get('summary', {})

    print("=== Detection Analysis ===")
    print(f"Total detections: {len(detections)}")
    print(f"Total frames: {metadata.get('total_frames', 'N/A')}")

    if len(detections) == 0:
        print("No detections found!")
        return

    # Analyze by label
    label_counts = Counter(d['label'] for d in detections)
    print(f"\nDetections by label:")
    for label, count in label_counts.most_common():
        percentage = 100.0 * count / len(detections)
        print(f"  {label}: {count} ({percentage:.1f}%)")

    # Confidence statistics
    confidences = [d['confidence'] for d in detections]
    print(f"\nConfidence statistics:")
    print(f"  Mean: {np.mean(confidences):.3f}")
    print(f"  Std: {np.std(confidences):.3f}")
    print(f"  Min: {np.min(confidences):.3f}")
    print(f"  Max: {np.max(confidences):.3f}")

    # Detection size analysis
    areas = [d['area'] for d in detections if 'area' in d]
    if areas:
        print(f"\nDetection size statistics (pixels²):")
        print(f"  Mean area: {np.mean(areas):.0f}")
        print(f"  Std area: {np.std(areas):.0f}")
        print(f"  Min area: {np.min(areas):.0f}")
        print(f"  Max area: {np.max(areas):.0f}")

def analyze_temporal_stability(data):
    """Analyze temporal stability of detections."""
    detections = data.get('detections', [])

    if not detections:
        return

    # Group detections by track_id
    tracks = defaultdict(list)
    for detection in detections:
        track_id = detection.get('track_id', -1)
        if track_id >= 0:
            tracks[track_id].append(detection)

    print(f"\n=== Temporal Stability Analysis ===")
    print(f"Number of tracks: {len(tracks)}")

    if len(tracks) == 0:
        print("No tracked detections found!")
        return

    # Analyze track stability
    stable_tracks = 0
    track_lengths = []
    label_changes = []

    for track_id, track_detections in tracks.items():
        track_lengths.append(len(track_detections))

        # Count label changes
        labels = [d['label'] for d in track_detections]
        changes = sum(1 for i in range(1, len(labels)) if labels[i] != labels[i-1])
        label_changes.append(changes)

        # Consider track stable if < 20% label changes
        stability = 1.0 - (changes / max(1, len(labels) - 1))
        if stability >= 0.8:
            stable_tracks += 1

    print(f"Stable tracks (>80%): {stable_tracks}/{len(tracks)} ({100.0*stable_tracks/len(tracks):.1f}%)")
    print(f"Average track length: {np.mean(track_lengths):.1f} frames")
    print(f"Average label changes per track: {np.mean(label_changes):.1f}")

def plot_detection_timeline(data, output_path=None):
    """Plot detection timeline."""
    detections = data.get('detections', [])

    if not detections:
        print("No detections to plot!")
        return

    # Extract timestamps and labels
    timestamps = []
    labels = []

    for detection in detections:
        timestamp_ms = detection.get('timestamp_ms', 0)
        timestamps.append(timestamp_ms / 1000.0)  # Convert to seconds
        labels.append(detection['label'])

    # Create timeline plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Detections over time
    unique_labels = list(set(labels))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    label_colors = dict(zip(unique_labels, colors))

    for i, (timestamp, label) in enumerate(zip(timestamps, labels)):
        ax1.scatter(timestamp, i, c=[label_colors[label]], alpha=0.7, s=20)

    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Detection Index')
    ax1.set_title('Traffic Sign Detections Timeline')
    ax1.grid(True, alpha=0.3)

    # Create legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                 markerfacecolor=label_colors[label],
                                 markersize=8, label=label)
                      for label in unique_labels]
    ax1.legend(handles=legend_elements, loc='upper right')

    # Plot 2: Detection frequency over time
    time_bins = np.arange(0, max(timestamps) + 1, 1.0)  # 1-second bins
    counts, _ = np.histogram(timestamps, bins=time_bins)

    ax2.bar(time_bins[:-1], counts, width=0.8, alpha=0.7, color='skyblue', edgecolor='navy')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Detections per Second')
    ax2.set_title('Detection Frequency Timeline')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Timeline plot saved to: {output_path}")
    else:
        plt.show()

def plot_confidence_distribution(data, output_path=None):
    """Plot confidence score distribution."""
    detections = data.get('detections', [])

    if not detections:
        return

    # Group confidences by label
    label_confidences = defaultdict(list)
    for detection in detections:
        label = detection['label']
        confidence = detection['confidence']
        label_confidences[label].append(confidence)

    # Create histogram plot
    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 1, 21)  # 20 bins from 0 to 1
    colors = plt.cm.Set3(np.linspace(0, 1, len(label_confidences)))

    for i, (label, confidences) in enumerate(label_confidences.items()):
        ax.hist(confidences, bins=bins, alpha=0.6, label=label,
               color=colors[i], edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Confidence Score Distribution by Sign Type')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confidence distribution plot saved to: {output_path}")
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser(description="Evaluate traffic sign recognition results")
    parser.add_argument("json_file", help="JSON results file to analyze")
    parser.add_argument("--plot-timeline", help="Save timeline plot to file")
    parser.add_argument("--plot-confidence", help="Save confidence distribution plot to file")
    parser.add_argument("--output-dir", help="Output directory for plots")

    args = parser.parse_args()

    # Load results
    data = load_results(args.json_file)
    if data is None:
        return 1

    # Perform analysis
    analyze_detections(data)
    analyze_temporal_stability(data)

    # Generate plots if requested
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.plot_timeline:
        timeline_path = args.plot_timeline
        if args.output_dir:
            timeline_path = Path(args.output_dir) / Path(args.plot_timeline).name
        plot_detection_timeline(data, str(timeline_path))

    if args.plot_confidence:
        confidence_path = args.plot_confidence
        if args.output_dir:
            confidence_path = Path(args.output_dir) / Path(args.plot_confidence).name
        plot_confidence_distribution(data, str(confidence_path))

    return 0

if __name__ == "__main__":
    exit(main())