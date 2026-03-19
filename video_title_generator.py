#!/usr/bin/env python3
"""
Video Title Generator using InternVL3_5-14B VLM

This script analyzes videos in the pedestrian_egocentric_video folder
and generates new titles using the InternVL3_5-14B vision-language model.
"""

import os
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from video_reader import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

# Constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    """Build image transformation pipeline."""
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """Find the closest aspect ratio from target ratios."""
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """Dynamically preprocess image into tiles."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # Calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # Find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    # Calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # Resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # Split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    """Get frame indices for uniform temporal sampling."""
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
        for idx in range(num_segments)
    ])
    return frame_indices


def load_video(video_path, bound=None, input_size=448, max_num=1, num_segments=32):
    """Load and preprocess video frames."""
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    frame_indices = get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)

    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
        img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        num_patches_list.append(pixel_values.shape[0])
        pixel_values_list.append(pixel_values)

    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list


def check_flash_attn_available():
    """Check if flash_attn is available."""
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def load_model(model_path='OpenGVLab/InternVL3_5-14B'):
    """Load the InternVL3_5-14B model and tokenizer."""
    print(f"Loading model from {model_path}...")

    # Check if flash_attn is available
    use_flash_attn = check_flash_attn_available()
    if use_flash_attn:
        print("Using flash attention for faster inference")
    else:
        print("flash_attn not available, using standard attention")

    model = AutoModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        load_in_8bit=False,
        low_cpu_mem_usage=True,
        use_flash_attn=use_flash_attn,
        trust_remote_code=True,
        device_map="auto"
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False
    )

    print("Model loaded successfully!")
    return model, tokenizer


def generate_video_title(model, tokenizer, video_path, old_title, num_segments=16):
    """Generate a new title for a video based on its content."""
    try:
        # Load video frames
        pixel_values, num_patches_list = load_video(
            video_path,
            num_segments=num_segments,
            max_num=1
        )
        pixel_values = pixel_values.to(torch.bfloat16).cuda()

        # Build the prompt with frame placeholders
        video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])

        prompt = f"""{video_prefix}
You are analyzing a video. The current title is: "{old_title}"

Please watch this video carefully and provide a new, accurate, and descriptive title that:
1. Describes the main action or scene in the video
2. Is concise (5-15 words)
3. Captures the key visual elements (location, people, actions)
4. If the old title is unrelated or incorrect compared to the actual video content, ignore it completely and create a title based solely on what you see in the video
5. Base your title on the actual visual content, not assumptions from the old title

Please respond with ONLY the new title, nothing else."""

        generation_config = dict(
            max_new_tokens=100,
            do_sample=False,
            temperature=0.0
        )

        response, _ = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
            num_patches_list=num_patches_list,
            history=None,
            return_history=True
        )

        # Clean up the response
        new_title = response.strip().strip('"').strip("'")

        # Clear GPU memory
        del pixel_values
        torch.cuda.empty_cache()

        return new_title

    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return old_title  # Return old title if processing fails


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Generate new video titles using InternVL3_5-14B VLM'
    )
    parser.add_argument(
        '--video-dir',
        type=str,
        default='pedestrian_egocentric_video',
        help='Directory containing videos and manifest.csv (default: pedestrian_egocentric_video)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='OpenGVLab/InternVL3_5-14B',
        help='Model path or HuggingFace model ID (default: OpenGVLab/InternVL3_5-14B)'
    )
    parser.add_argument(
        '--num-segments',
        type=int,
        default=16,
        help='Number of frames to extract from each video (default: 16)'
    )
    args = parser.parse_args()

    # Resolve paths (support both relative and absolute)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isabs(args.video_dir):
        base_dir = args.video_dir
    else:
        base_dir = os.path.join(script_dir, args.video_dir)

    manifest_path = os.path.join(base_dir, 'manifest.csv')
    output_path = os.path.join(base_dir, 'manifest_titled.csv')

    # Load manifest
    print(f"Loading manifest from {manifest_path}...")
    df = pd.read_csv(manifest_path)
    print(f"Found {len(df)} videos in manifest")

    # Load model
    model, tokenizer = load_model(args.model)

    # Process each video
    new_titles = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing videos"):
        video_filename = row['filename']
        video_path = os.path.join(base_dir, video_filename)
        old_title = row['title']

        if os.path.exists(video_path):
            print(f"\nProcessing: {video_filename}")
            print(f"Old title: {old_title}")

            new_title = generate_video_title(
                model,
                tokenizer,
                video_path,
                old_title,
                num_segments=args.num_segments
            )

            print(f"New title: {new_title}")
            new_titles.append(new_title)
        else:
            print(f"\nVideo not found: {video_path}")
            new_titles.append(old_title)  # Keep old title if video not found

    # Add new_title column to the left of title column
    if 'new_title' in df.columns:
        # Update existing column
        df['new_title'] = new_titles
    else:
        # Insert new column to the left of title
        title_col_idx = df.columns.get_loc('title')
        df.insert(title_col_idx, 'new_title', new_titles)

    # Save updated manifest
    df.to_csv(output_path, index=False)
    print(f"\nUpdated manifest saved to {output_path}")
    print(f"Added 'new_title' column with {len(new_titles)} entries")


if __name__ == '__main__':
    main()
