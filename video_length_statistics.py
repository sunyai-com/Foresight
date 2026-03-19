import csv
import os

def summarize_video_lengths(manifest_path):
    """
    Computes summary statistics (total, average, min, max) for video lengths
    from a manifest CSV file.

    Args:
        manifest_path (str): The path to the manifest CSV file.

    Returns:
        dict: A dictionary containing the summary statistics, or None if an error occurs.
    """
    durations = []
    try:
        with open(manifest_path, mode='r', newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                try:
                    duration = float(row['duration'])
                    durations.append(duration)
                except (ValueError, KeyError) as e:
                    print(f"Warning: Could not parse duration for row {row}. Error: {e}")
                    continue
    except FileNotFoundError:
        print(f"Error: Manifest file not found at {manifest_path}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while reading the manifest file: {e}")
        return None

    if not durations:
        return {"total_duration": 0, "average_duration": 0, "min_duration": 0, "max_duration": 0, "num_videos": 0}

    total_duration = sum(durations)
    average_duration = total_duration / len(durations)
    min_duration = min(durations)
    max_duration = max(durations)

    return {
        "total_duration": total_duration,
        "average_duration": average_duration,
        "min_duration": min_duration,
        "max_duration": max_duration,
        "num_videos": len(durations)
    }

if __name__ == "__main__":
    manifest_file = "pedestrian_egocentric_video/manifest.csv"
    
    # Ensure the script is run from the project root or adjust path accordingly
    if not os.path.exists(manifest_file):
        print(f"Error: '{manifest_file}' not found. Please ensure you are running this script from the project root directory or adjust the path.")
    else:
        summary = summarize_video_lengths(manifest_file)

        if summary:
            print("\n--- Video Length Summary ---")
            print(f"Total number of videos: {summary['num_videos']}")
            print(f"Total duration: {summary['total_duration']:.2f} seconds")
            print(f"Average duration: {summary['average_duration']:.2f} seconds")
            print(f"Minimum duration: {summary['min_duration']:.2f} seconds")
            print(f"Maximum duration: {summary['max_duration']:.2f} seconds")
