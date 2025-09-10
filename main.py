import argparse
from video_reader import read_video_frames
from vlm_wrapper import get_vlm

def parse_sentences(text_path):
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()
    # 按句号分句
    sentences = [s.strip() for s in text.replace('\n', ' ').split('.') if s.strip()]
    return sentences

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--text_path', type=str, required=True)
    parser.add_argument('--vlm', type=str, default='dummy')
    parser.add_argument('--target_fps', type=int, default=2)
    parser.add_argument('--orig_fps', type=int, default=4)
    args = parser.parse_args()

    frames, frame_names = read_video_frames(args.image_dir, args.target_fps, args.orig_fps)
    sentences = parse_sentences(args.text_path)
    vlm = get_vlm(args.vlm)
    segments = vlm.get_sentence_segments(frames, sentences)

    # 输出每句话对应的帧区间
    for i, (start, end) in enumerate(segments):
        print(f"Sentence {i+1}: {sentences[i]}")
        print(f"  Frames: {frame_names[start]} ~ {frame_names[end-1]}")

if __name__ == '__main__':
    main()
